use std::{sync::Arc, time::Instant};

use axum::{
    body::{to_bytes, Body},
    extract::Request,
    http::{header::CONTENT_TYPE, HeaderMap, HeaderValue, Method, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use futures_util::{stream, StreamExt};
use reqwest::Client;
use tracing::{debug, error};

use crate::{
    app_context::AppContext,
    config::types::RetryConfig,
    core::{
        is_retryable_status, is_worker_fault, AttachedBody, ConnectionMode, RetryExecutor, Worker, WorkerLoadGuard,
        WorkerRegistry, WorkerType, UNKNOWN_MODEL_ID,
    },
    observability::{
        events::{self, Event},
        metrics::{bool_to_static_str, metrics_labels, Metrics},
        otel_trace::inject_trace_context_http,
    },
    policies::{PolicyRegistry, SelectWorkerInfo},
    protocols::{
        chat::ChatCompletionRequest,
        classify::ClassifyRequest,
        common::GenerationRequest,
        completion::CompletionRequest,
        embedding::EmbeddingRequest,
        generate::GenerateRequest,
        messages::CreateMessageRequest,
        rerank::{RerankRequest, RerankResponse, RerankResult},
        responses::{ResponsesGetParams, ResponsesRequest},
    },
    routers::{
        error::{self, extract_error_code_from_response},
        grpc::utils::{error_type_from_status, route_to_endpoint},
        header_utils,
        streaming_utils::BreakerTrackedStream,
        RouterTrait,
    },
};

/// `X-SMG-Error-Code` of a pd-router's 429 when every prefill of its pair
/// refused the request at admission (`pd_router.rs`). 429s for key or
/// concurrency limits carry other codes and are never retried.
const PREFILL_BUSY: &str = "prefill_busy";

/// Response extension: the worker an attempt was sent to.
#[derive(Clone)]
struct AttemptWorker(String);

/// Regular router that uses injected load balancing policies
pub struct Router {
    worker_registry: Arc<WorkerRegistry>,
    policy_registry: Arc<PolicyRegistry>,
    client: Client,
    dp_aware: bool,
    enable_igw: bool,
    retry_config: RetryConfig,
    retry_prefill_busy: bool,
}

impl std::fmt::Debug for Router {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Router")
            .field("worker_registry", &self.worker_registry)
            .field("policy_registry", &self.policy_registry)
            .field("client", &self.client)
            .field("dp_aware", &self.dp_aware)
            .field("enable_igw", &self.enable_igw)
            .field("retry_config", &self.retry_config)
            .field("retry_prefill_busy", &self.retry_prefill_busy)
            .finish()
    }
}

impl Router {
    /// Create a new router with injected policy and client
    pub async fn new(ctx: &Arc<AppContext>) -> Result<Self, String> {
        Ok(Router {
            worker_registry: ctx.worker_registry.clone(),
            policy_registry: ctx.policy_registry.clone(),
            client: ctx.client.clone(),
            dp_aware: ctx.router_config.dp_aware,
            enable_igw: ctx.router_config.enable_igw,
            retry_config: ctx.router_config.effective_retry_config(),
            retry_prefill_busy: ctx.router_config.retry_prefill_busy,
        })
    }

    fn select_first_worker(&self) -> Result<String, String> {
        let workers = self.worker_registry.get_all();
        let healthy_workers: Vec<_> = workers.iter().filter(|w| w.is_healthy()).collect();
        if healthy_workers.is_empty() {
            Err("No workers are available".to_string())
        } else {
            Ok(healthy_workers[0].url().to_string())
        }
    }

    async fn proxy_get_request(&self, req: Request<Body>, endpoint: &str) -> Response {
        let headers = header_utils::copy_request_headers(&req);

        match self.select_first_worker() {
            Ok(worker_url) => {
                let mut request_builder = self.client.get(format!("{}/{}", worker_url, endpoint));
                for (name, value) in headers {
                    if header_utils::should_forward_request_header(&name) {
                        request_builder = request_builder.header(name, value);
                    }
                }

                match request_builder.send().await {
                    Ok(res) => {
                        let status = StatusCode::from_u16(res.status().as_u16())
                            .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);

                        // Preserve headers from backend
                        let response_headers =
                            header_utils::preserve_response_headers(res.headers());

                        match res.bytes().await {
                            Ok(body) => {
                                let mut response = Response::new(Body::from(body));
                                *response.status_mut() = status;
                                *response.headers_mut() = response_headers;
                                response
                            }
                            Err(e) => error::internal_error(
                                "read_response_failed",
                                format!("Failed to read response: {}", e),
                            ),
                        }
                    }
                    Err(e) => convert_reqwest_error(e),
                }
            }
            Err(e) => error::service_unavailable("no_workers", e),
        }
    }

    /// Select worker for a specific model considering circuit breaker state
    async fn select_worker_for_model(
        &self,
        model_id: Option<&str>,
        backends: Option<&[String]>,
        text: Option<&str>,
        headers: Option<&HeaderMap>,
        excluded: &[String],
    ) -> Option<Arc<dyn Worker>> {
        let effective_model_id = if !self.enable_igw { None } else { model_id };

        // Get workers for the specified model O(1), filtered by connection mode
        let workers = if let Some(backends) = backends {
            self.worker_registry.workers_for_backends(backends)
        } else {
            self.worker_registry.get_workers_filtered(
                effective_model_id,
                Some(WorkerType::Regular),
                Some(ConnectionMode::Http),
                None,  // any runtime type
                false, // get all workers, we'll filter by is_available() next
            )
        };

        let available: Vec<Arc<dyn Worker>> = workers
            .iter()
            .filter(|w| w.is_available() && !excluded.iter().any(|url| url == w.url()))
            .cloned()
            .collect();
        if available.is_empty() {
            return None;
        }

        // Get the appropriate policy for this model
        let policy = match model_id {
            Some(model) => self.policy_registry.get_policy_or_default(model),
            None => self.policy_registry.get_default_policy(),
        };

        // Get cached hash ring for consistent hashing (O(log n) lookup)
        let hash_ring = if let Some(backends) = backends {
            Some(self.worker_registry.hash_ring_for_backends(backends))
        } else {
            self.worker_registry
                .get_hash_ring(effective_model_id.unwrap_or(UNKNOWN_MODEL_ID))
        };

        let idx = policy
            .select_worker(
                &available,
                &SelectWorkerInfo {
                    request_text: text,
                    tokens: None, // HTTP doesn't have tokens, use gRPC for PrefixHash
                    headers,
                    hash_ring,
                    excluded,
                },
            )
            .await?;

        // Record worker selection metric (Layer 3)
        Metrics::record_worker_selection(
            metrics_labels::WORKER_REGULAR,
            metrics_labels::CONNECTION_HTTP,
            model_id.unwrap_or(UNKNOWN_MODEL_ID),
            policy.name(),
        );

        Some(available[idx].clone())
    }

    /// Whether a selection for this model could still land on an available
    /// worker outside `excluded`.
    fn model_workers(
        &self,
        model_id: Option<&str>,
        backends: Option<&[String]>,
    ) -> Vec<Arc<dyn Worker>> {
        let effective_model_id = if !self.enable_igw { None } else { model_id };
        match backends {
            Some(backends) => self.worker_registry.workers_for_backends(backends),
            None => self.worker_registry.get_workers_filtered(
                effective_model_id,
                Some(WorkerType::Regular),
                Some(ConnectionMode::Http),
                None,
                false,
            ),
        }
    }

    fn has_untried_worker(
        &self,
        model_id: Option<&str>,
        backends: Option<&[String]>,
        excluded: &[String],
    ) -> bool {
        self.model_workers(model_id, backends)
            .iter()
            .any(|w| w.is_available() && !excluded.iter().any(|url| url == w.url()))
    }

    /// Whether this request has no worker with enough of it cached to keep it
    /// there (asked before the first attempt, which records it in the tree).
    /// Only such requests are retried elsewhere: moving a continuing conversation
    /// re-prefills it cold on the other worker.
    fn is_low_cache_match(
        &self,
        model_id: Option<&str>,
        backends: Option<&[String]>,
        text: &str,
    ) -> bool {
        let policy = match model_id {
            Some(model) => self.policy_registry.get_policy_or_default(model),
            None => self.policy_registry.get_default_policy(),
        };
        let workers: Vec<_> = self
            .model_workers(model_id, backends)
            .into_iter()
            .filter(|w| w.is_available())
            .collect();
        policy.is_low_cache_match(&workers, text).unwrap_or(true)
    }

    /// Whether `res` is a pd-router's prefill-admission refusal that may be
    /// retried once on a pd-router this request has not tried (upstream
    /// sgl-router retries Backpressure on untried workers, #55696/#55699). The
    /// refusing worker is excluded from every later attempt.
    fn retry_prefill_busy_elsewhere(
        &self,
        res: &Response,
        attempt: u32,
        model_id: Option<&str>,
        backends: Option<&[String]>,
        low_match: bool,
        excluded: &std::sync::Mutex<Vec<String>>,
        retried: &std::sync::atomic::AtomicBool,
    ) -> bool {
        use std::sync::atomic::Ordering;
        if !self.retry_prefill_busy
            || res.status() != StatusCode::TOO_MANY_REQUESTS
            || extract_error_code_from_response(res) != PREFILL_BUSY
        {
            return false;
        }
        let outcome = if !low_match {
            "kept_affinity"
        } else if retried.load(Ordering::Relaxed) {
            "refused_again"
        } else if attempt + 1 >= self.retry_config.max_retries.max(1) {
            "no_retry_budget"
        } else if let Some(AttemptWorker(url)) = res.extensions().get::<AttemptWorker>() {
            let mut excluded = excluded.lock().unwrap();
            excluded.push(url.clone());
            if self.has_untried_worker(model_id, backends, &excluded) {
                retried.store(true, Ordering::Relaxed);
                "retried"
            } else {
                "no_untried_worker"
            }
        } else {
            "no_untried_worker"
        };
        Metrics::record_prefill_busy_retry(outcome);
        outcome == "retried"
    }

    pub async fn route_typed_request<T: GenerationRequest + serde::Serialize + Clone>(
        &self,
        headers: Option<&HeaderMap>,
        typed_req: &T,
        route: &'static str,
        model_id: Option<&str>,
    ) -> Response {
        let start = Instant::now();
        let is_stream = typed_req.is_stream();
        let text = typed_req.extract_text_for_routing();
        let model = model_id.unwrap_or(UNKNOWN_MODEL_ID);
        // Resolve once. A route change cannot retarget an accepted request
        // or any of its retry attempts to another model.
        let backends = self.worker_registry.resolve_model_route(model_id);
        let selected_backend = std::sync::Mutex::new(None::<String>);
        let endpoint = route_to_endpoint(route);
        // pd-routers that refused this request at prefill admission.
        let excluded = std::sync::Mutex::new(Vec::<String>::new());
        let busy_retried = std::sync::atomic::AtomicBool::new(false);
        let low_match = self.retry_prefill_busy
            && self.is_low_cache_match(model_id, backends.as_deref(), &text);

        // Record request start (Layer 2)
        Metrics::record_router_request(
            metrics_labels::ROUTER_HTTP,
            metrics_labels::BACKEND_REGULAR,
            metrics_labels::CONNECTION_HTTP,
            model,
            endpoint,
            bool_to_static_str(is_stream),
        );

        let response = RetryExecutor::execute_response_with_retry(
            &self.retry_config,
            // operation per attempt
            |_: u32| async {
                let excluded = excluded.lock().unwrap().clone();
                let res = self
                    .route_typed_request_once(
                        headers,
                        typed_req,
                        route,
                        model_id,
                        backends.as_deref(),
                        &selected_backend,
                        is_stream,
                        &text,
                        &excluded,
                    )
                    .await;

                // Need to be outside `route_typed_request_once` because that function has multiple return paths
                Metrics::record_router_upstream_response(
                    metrics_labels::ROUTER_HTTP,
                    res.status().as_u16(),
                    extract_error_code_from_response(&res),
                );

                res
            },
            // should_retry predicate
            |res, attempt| {
                is_retryable_status(res.status())
                    || self.retry_prefill_busy_elsewhere(
                        res,
                        attempt,
                        model_id,
                        backends.as_deref(),
                        low_match,
                        &excluded,
                        &busy_retried,
                    )
            },
            // on_backoff hook
            |delay, attempt| {
                // Layer 3 worker metrics
                Metrics::record_worker_retry(metrics_labels::WORKER_REGULAR, endpoint);
                Metrics::record_worker_retry_backoff(attempt, delay);
            },
            // on_exhausted hook
            || {
                Metrics::record_worker_retries_exhausted(metrics_labels::WORKER_REGULAR, endpoint);
            },
        )
        .await;
        if busy_retried.load(std::sync::atomic::Ordering::Relaxed) && response.status().is_success() {
            Metrics::record_prefill_busy_retry("rescued");
        }

        if response.status().is_success() {
            let duration = start.elapsed();
            Metrics::record_router_duration(
                metrics_labels::ROUTER_HTTP,
                metrics_labels::BACKEND_REGULAR,
                metrics_labels::CONNECTION_HTTP,
                model,
                endpoint,
                duration,
            );
        } else if !is_retryable_status(response.status()) {
            Metrics::record_router_error(
                metrics_labels::ROUTER_HTTP,
                metrics_labels::BACKEND_REGULAR,
                metrics_labels::CONNECTION_HTTP,
                model,
                endpoint,
                error_type_from_status(response.status()),
            );
        }

        response
    }

    async fn route_typed_request_once<T: GenerationRequest + serde::Serialize + Clone>(
        &self,
        headers: Option<&HeaderMap>,
        typed_req: &T,
        route: &'static str,
        model_id: Option<&str>,
        backends: Option<&[String]>,
        selected_backend: &std::sync::Mutex<Option<String>>,
        is_stream: bool,
        text: &str,
        excluded: &[String],
    ) -> Response {
        // Admission shares the withdrawal lock. A selection made before the
        // fence must retry rather than send a request after withdrawal.
        let (worker, load_guard) = loop {
            let pinned = selected_backend.lock().unwrap().clone();
            let worker = match self
                .select_worker_for_model(
                    model_id,
                    pinned.as_ref().map(std::slice::from_ref).or(backends),
                    Some(text),
                    headers,
                    excluded,
                )
                .await
            {
                Some(worker) => worker,
                None => {
                    return error::service_unavailable(
                        "no_available_workers",
                        "No available workers",
                    )
                }
            };
            if let Some(guard) = self
                .worker_registry
                .admit_http_request(worker.clone(), headers)
            {
                if backends.is_some() {
                    let mut pinned = selected_backend.lock().unwrap();
                    if pinned.is_none() {
                        *pinned = Some(worker.model_id().to_string());
                    }
                }
                break (worker, Some(guard));
            }
        };

        // Note: Using borrowed reference avoids heap allocation
        events::RequestSentEvent { url: worker.url() }.emit();
        let mut headers_with_trace = headers.cloned().unwrap_or_default();
        inject_trace_context_http(&mut headers_with_trace);
        let headers = Some(&headers_with_trace);

        let response = self
            .send_typed_request(
                headers,
                typed_req,
                route,
                &worker,
                backends.map(|_| worker.model_id()),
                is_stream,
                load_guard,
            )
            .await;

        events::RequestReceivedEvent {}.emit();

        let mut response = response;
        response
            .extensions_mut()
            .insert(AttemptWorker(worker.url().to_string()));
        let status = response.status();
        // For streaming responses, the wrapped body (`BreakerTrackedStream`)
        // records the circuit-breaker outcome once the stream actually
        // terminates (success on clean end, failure on mid-stream error).
        // Recording it eagerly here based on the initial status code would
        // mask "200-then-broken" workers — every request would tick a
        // success before the stream had a chance to error out.
        if !is_stream {
            // A 4xx (a bad request, correctly refused) is not a worker fault.
            worker.record_outcome(!is_worker_fault(status));
        }

        // Record worker errors for server errors (5xx)
        if status.is_server_error() {
            Metrics::record_worker_error(
                metrics_labels::WORKER_REGULAR,
                metrics_labels::CONNECTION_HTTP,
                error_type_from_status(status),
            );
        }

        response
    }

    // Helper: return base worker URL (strips DP suffix when enabled)
    fn worker_base_url(&self, worker_url: &str) -> String {
        if self.dp_aware {
            if let Ok((prefix, _)) = Self::extract_dp_rank(worker_url) {
                return prefix.to_string();
            }
        }
        worker_url.to_string()
    }

    // Generic simple routing for GET/POST without JSON body
    async fn route_simple_request(
        &self,
        headers: Option<&HeaderMap>,
        endpoint: &str,
        method: Method,
    ) -> Response {
        // TODO: currently the sglang worker is using in-memory state management, so this implementation has to fan out to all workers.
        // Eventually, we need to have router to manage the chat history with a proper database, will update this implementation accordingly.
        let workers = self.worker_registry.get_all();
        if workers.is_empty() {
            return error::service_unavailable("no_workers", "No available workers");
        }

        let filtered_headers: Vec<_> = headers
            .map(|hdrs| {
                hdrs.iter()
                    .filter(|(name, _)| header_utils::should_forward_request_header(name.as_str()))
                    .collect()
            })
            .unwrap_or_default();

        let futures: Vec<_> = workers
            .into_iter()
            .map(|worker| {
                let worker_url = worker.url();
                let base = self.worker_base_url(worker_url);
                let url = format!("{}/{}", base, endpoint);
                let client = self.client.clone();
                let method = method.clone();

                let headers = filtered_headers.clone();

                let api_key = worker.api_key().clone();

                async move {
                    let mut request_builder = match method {
                        Method::GET => client.get(url),
                        Method::POST => client.post(url),
                        _ => {
                            return Err(error::method_not_allowed(
                                "unsupported_method",
                                "Unsupported method for simple routing",
                            ))
                        }
                    };

                    if let Some(key) = api_key {
                        let mut auth_header = String::with_capacity(7 + key.len());
                        auth_header.push_str("Bearer ");
                        auth_header.push_str(&key);
                        request_builder = request_builder.header("Authorization", auth_header);
                    }

                    for (name, value) in headers {
                        request_builder = request_builder.header(name.clone(), value.clone());
                    }

                    request_builder.send().await.map_err(convert_reqwest_error)
                }
            })
            .collect();

        // Now execute the collected futures concurrently
        let mut stream = stream::iter(futures).buffer_unordered(32);
        let mut last_response: Option<Response> = None;

        while let Some(result) = stream.next().await {
            match result {
                Ok(res) => {
                    let status = StatusCode::from_u16(res.status().as_u16())
                        .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);

                    let response_headers = header_utils::preserve_response_headers(res.headers());

                    match res.bytes().await {
                        Ok(body) => {
                            let mut response = Response::new(Body::from(body));
                            *response.status_mut() = status;
                            *response.headers_mut() = response_headers;

                            if status.is_success() {
                                return response;
                            }
                            last_response = Some(response);
                        }
                        Err(e) => {
                            last_response = Some(error::internal_error(
                                "read_response_failed",
                                format!("Failed to read response: {}", e),
                            ));
                        }
                    }
                }
                Err(e) => {
                    last_response = Some(e);
                }
            }
        }

        last_response
            .unwrap_or_else(|| error::bad_gateway("no_worker_response", "No worker response"))
    }

    // Route a GET request with provided headers to a specific endpoint
    async fn route_get_request(&self, headers: Option<&HeaderMap>, endpoint: &str) -> Response {
        self.route_simple_request(headers, endpoint, Method::GET)
            .await
    }

    // Route a POST request with empty body to a specific endpoint
    async fn route_post_empty_request(
        &self,
        headers: Option<&HeaderMap>,
        endpoint: &str,
    ) -> Response {
        self.route_simple_request(headers, endpoint, Method::POST)
            .await
    }

    // TODO (rui): Better accommodate to the Worker abstraction
    fn extract_dp_rank(worker_url: &str) -> Result<(&str, usize), String> {
        let parts: Vec<&str> = worker_url.split('@').collect();
        if parts.len() != 2 {
            return Err(format!("invalid worker_url format: {}", worker_url));
        }

        // Parse the second part (dp_rank) into an integer
        match parts[1].parse::<usize>() {
            Ok(dp_rank) => Ok((parts[0], dp_rank)),
            Err(_) => Err(format!(
                "failed to parse dp_rank from worker_url: {}",
                worker_url
            )),
        }
    }

    // Send typed request directly without conversion
    async fn send_typed_request<T: serde::Serialize>(
        &self,
        headers: Option<&HeaderMap>,
        typed_req: &T,
        route: &'static str,
        worker: &Arc<dyn Worker>,
        model_override: Option<&str>,
        is_stream: bool,
        load_guard: Option<WorkerLoadGuard>,
    ) -> Response {
        let worker_url = worker.url();
        let api_key = worker.api_key().clone();

        // Static key string to avoid per-request allocations
        const DP_RANK_KEY: &str = "data_parallel_rank";

        let mut request_builder = if self.dp_aware {
            let (worker_url_prefix, dp_rank) = match Self::extract_dp_rank(worker_url) {
                Ok(tup) => tup,
                Err(e) => {
                    error!("Failed to extract dp_rank: {}", e);
                    return error::internal_error(
                        "dp_rank_extraction_failed",
                        format!("Failed to extract dp_rank: {}", e),
                    );
                }
            };

            let mut json_val = match serde_json::to_value(typed_req) {
                Ok(j) => j,
                Err(e) => {
                    return error::bad_request(
                        "serialization_failed",
                        format!("Convert into serde_json::Value failed: {}", e),
                    );
                }
            };

            if let Some(map) = json_val.as_object_mut() {
                if let Some(model) = model_override {
                    if map.contains_key("model") {
                        map.insert("model".into(), serde_json::json!(model));
                    }
                }
                // Use static key string to avoid allocation
                map.insert(DP_RANK_KEY.to_string(), serde_json::json!(dp_rank));
                // Only serialize if debug logging is enabled to avoid CPU overhead
                if tracing::enabled!(tracing::Level::DEBUG) {
                    debug!(
                        "Modified request body: {}",
                        serde_json::to_string(&json_val).unwrap_or_else(|_| String::from("ERR"))
                    );
                }
            } else {
                return error::bad_request(
                    "dp_rank_insertion_failed",
                    "Failed to insert the data_parallel_rank field into the request body",
                );
            }

            self.client
                .post(format!("{}{}", worker_url_prefix, route))
                .json(&json_val)
        } else if let Some(model) = model_override {
            let mut value = match serde_json::to_value(typed_req) {
                Ok(value) => value,
                Err(_) => {
                    return error::bad_request(
                        "serialization_failed",
                        "Cannot encode the routed request",
                    )
                }
            };
            if let Some(map) = value.as_object_mut() {
                if map.contains_key("model") {
                    map.insert("model".into(), serde_json::json!(model));
                }
            }
            self.client
                .post(format!("{}{}", worker_url, route))
                .json(&value)
        } else {
            self.client
                .post(format!("{}{}", worker_url, route))
                .json(typed_req) // Use json() directly with typed request
        };

        if let Some(key) = api_key {
            // Pre-allocate string with capacity to avoid reallocation
            let mut auth_header = String::with_capacity(7 + key.len());
            auth_header.push_str("Bearer ");
            auth_header.push_str(&key);
            request_builder = request_builder.header("Authorization", auth_header);
        }

        if let Some(headers) = headers {
            for (name, value) in headers {
                if header_utils::should_forward_request_header(name.as_str()) {
                    request_builder = request_builder.header(name, value);
                }
            }
        }

        let res = match request_builder.send().await {
            Ok(res) => res,
            Err(e) => {
                error!(
                    "Failed to send typed request worker_url={} route={} error={}",
                    worker_url, route, e
                );

                // For streaming requests the caller skips the eager
                // `record_outcome` on the assumption that a
                // `BreakerTrackedStream` will tick the breaker on drop —
                // but no tracked stream is installed when send() fails
                // before any response stream exists. Record the failure
                // here so a worker flapping at the TCP layer doesn't
                // stay permanently selectable. Non-streaming requests
                // are already covered by the caller's
                // `worker.record_outcome(status.is_success())`, so
                // gating on `is_stream` avoids double-counting.
                if is_stream {
                    worker.record_outcome(false);
                }
                return convert_reqwest_error(e);
            }
        };

        let status = StatusCode::from_u16(res.status().as_u16())
            .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);

        if !is_stream {
            // For non-streaming requests, preserve headers
            let response_headers = header_utils::preserve_response_headers(res.headers());

            let response = match res.bytes().await {
                Ok(body) => {
                    let mut response = Response::new(Body::from(body));
                    *response.status_mut() = status;
                    *response.headers_mut() = response_headers;
                    response
                }
                Err(e) => {
                    let error_msg = format!("Failed to get response body: {}", e);
                    error::internal_error("read_response_body_failed", error_msg)
                }
            };

            // Keep admission counted until the client response body is released.
            match load_guard {
                Some(guard) => AttachedBody::wrap_response(response, guard),
                None => response,
            }
        } else {
            // Preserve headers for streaming response
            let mut response_headers = header_utils::preserve_response_headers(res.headers());
            // Ensure we set the correct content-type for SSE
            response_headers.insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));

            // Pass the reqwest byte stream straight through as the response body.
            // Dropping the response body drops this stream, which closes the
            // upstream HTTP connection and lets the engine abort generation —
            // no spawned task or channel needed. `BreakerTrackedStream`
            // updates the worker's circuit breaker exactly once on drop:
            // success on clean end, failure on stream error, neither on
            // client disconnect. For non-2xx responses we pre-mark the
            // wrapper as Errored — otherwise the small error body would
            // stream cleanly to `None` and Drop would record a spurious
            // success (and the streaming branch also skips the eager
            // `record_outcome` above).
            let mut tracked = BreakerTrackedStream::new(
                res.bytes_stream(),
                worker.clone(),
                worker_url.to_string(),
            );
            // A 4xx (a bad request, correctly refused) is not a worker fault.
            if is_worker_fault(status) {
                tracked.mark_errored();
            }
            let body = Body::from_stream(tracked);

            let mut response = Response::new(body);
            *response.status_mut() = status;
            *response.headers_mut() = response_headers;

            // Attach load guard to response body for proper RAII lifecycle
            // Guard is dropped when response body is consumed or client disconnects
            if let Some(guard) = load_guard {
                response = AttachedBody::wrap_response(response, guard);
            }
            response
        }
    }

    async fn build_rerank_response(
        req: &RerankRequest,
        response: Response,
    ) -> anyhow::Result<Response> {
        let (_, response_body) = response.into_parts();
        let body_bytes = to_bytes(response_body, usize::MAX).await?;
        let rerank_results = serde_json::from_slice::<Vec<RerankResult>>(&body_bytes)?;
        let mut rerank_response =
            RerankResponse::new(rerank_results, req.model.clone(), req.rid.clone());
        // Sorting is handled by Python worker (serving_rerank.py)
        if let Some(top_k) = req.top_k {
            rerank_response.apply_top_k(top_k);
        }
        if !req.return_documents {
            rerank_response.drop_documents();
        }
        Ok(Json(rerank_response).into_response())
    }
}

fn convert_reqwest_error(e: reqwest::Error) -> Response {
    let url = e
        .url()
        .map(|u| u.to_string())
        .unwrap_or_else(|| "unknown".to_string());
    let message = format!("{}. URL: {}", e, url);

    // TODO improve error status code
    let (status, code) = if let Some(upstream_status) = e.status() {
        (upstream_status, "call_upstream_status_error")
    } else if e.is_builder() {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "call_upstream_builder_error",
        )
    } else if e.is_request() {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "call_upstream_request_error",
        )
    } else if e.is_redirect() {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "call_upstream_redirect_error",
        )
    } else if e.is_body() {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "call_upstream_body_error",
        )
    } else if e.is_decode() {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "call_upstream_decode_error",
        )
    } else if e.is_timeout() {
        (StatusCode::GATEWAY_TIMEOUT, "call_upstream_timeout")
    } else if e.is_connect() {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "call_upstream_connection_failed",
        )
    } else {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "call_upstream_request_failed",
        )
    };

    error::create_error(status, code, message)
}

use async_trait::async_trait;

#[async_trait]
impl RouterTrait for Router {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn health_generate(&self, req: Request<Body>) -> Response {
        self.proxy_get_request(req, "health_generate").await
    }

    async fn get_server_info(&self, req: Request<Body>) -> Response {
        self.proxy_get_request(req, "server_info").await
    }

    async fn get_models(&self, req: Request<Body>) -> Response {
        self.proxy_get_request(req, "v1/models").await
    }

    async fn get_model_info(&self, req: Request<Body>) -> Response {
        self.proxy_get_request(req, "model_info").await
    }

    async fn route_generate(
        &self,
        headers: Option<&HeaderMap>,
        body: &GenerateRequest,
        model_id: Option<&str>,
    ) -> Response {
        self.route_typed_request(headers, body, "/generate", model_id)
            .await
    }

    async fn route_chat(
        &self,
        headers: Option<&HeaderMap>,
        body: &ChatCompletionRequest,
        model_id: Option<&str>,
    ) -> Response {
        self.route_typed_request(headers, body, "/v1/chat/completions", model_id)
            .await
    }

    async fn route_completion(
        &self,
        headers: Option<&HeaderMap>,
        body: &CompletionRequest,
        model_id: Option<&str>,
    ) -> Response {
        self.route_typed_request(headers, body, "/v1/completions", model_id)
            .await
    }

    async fn route_messages(
        &self,
        headers: Option<&HeaderMap>,
        body: &CreateMessageRequest,
        model_id: Option<&str>,
    ) -> Response {
        self.route_typed_request(headers, body, "/v1/messages", model_id)
            .await
    }

    async fn route_responses(
        &self,
        headers: Option<&HeaderMap>,
        body: &ResponsesRequest,
        model_id: Option<&str>,
    ) -> Response {
        self.route_typed_request(headers, body, "/v1/responses", model_id)
            .await
    }

    async fn get_response(
        &self,
        headers: Option<&HeaderMap>,
        response_id: &str,
        _params: &ResponsesGetParams,
    ) -> Response {
        let endpoint = format!("v1/responses/{}", response_id);
        self.route_get_request(headers, &endpoint).await
    }

    async fn cancel_response(&self, headers: Option<&HeaderMap>, response_id: &str) -> Response {
        let endpoint = format!("v1/responses/{}/cancel", response_id);
        self.route_post_empty_request(headers, &endpoint).await
    }

    async fn route_embeddings(
        &self,
        headers: Option<&HeaderMap>,
        body: &EmbeddingRequest,
        model_id: Option<&str>,
    ) -> Response {
        self.route_typed_request(headers, body, "/v1/embeddings", model_id)
            .await
    }

    async fn route_classify(
        &self,
        headers: Option<&HeaderMap>,
        body: &ClassifyRequest,
        model_id: Option<&str>,
    ) -> Response {
        self.route_typed_request(headers, body, "/v1/classify", model_id)
            .await
    }

    async fn route_rerank(
        &self,
        headers: Option<&HeaderMap>,
        body: &RerankRequest,
        model_id: Option<&str>,
    ) -> Response {
        let response = self
            .route_typed_request(headers, body, "/v1/rerank", model_id)
            .await;
        if response.status().is_success() {
            match Self::build_rerank_response(body, response).await {
                Ok(rerank_response) => rerank_response,
                Err(e) => {
                    error!("Failed to build rerank response: {}", e);
                    return error::internal_error(
                        "rerank_response_build_failed",
                        "Failed to build rerank response",
                    );
                }
            }
        } else {
            response
        }
    }

    fn router_type(&self) -> &'static str {
        "regular"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::BasicWorkerBuilder;

    async fn spawn_worker(
        router: &Router,
        status: StatusCode,
        code: Option<&'static str>,
        hits: Arc<std::sync::atomic::AtomicU32>,
    ) -> tokio::task::JoinHandle<()> {
        let backend = axum::Router::new().route(
            "/v1/completions",
            axum::routing::post(move || {
                let hits = hits.clone();
                async move {
                    hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    match code {
                        Some(code) => error::too_many_requests(code, "busy", 5),
                        None => (status, Json(serde_json::json!({"ok": true}))).into_response(),
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            axum::serve(listener, backend).await.unwrap();
        });
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(&url)
                .worker_type(WorkerType::Regular)
                .build(),
        );
        router.worker_registry.register(worker);
        server
    }

    fn empty_router(retry_prefill_busy: bool) -> Router {
        let mut router = create_test_regular_router();
        for (id, _) in router.worker_registry.get_all_with_ids() {
            router.worker_registry.remove(&id);
        }
        router.retry_prefill_busy = retry_prefill_busy;
        router.retry_config = RetryConfig {
            max_retries: 2,
            initial_backoff_ms: 1,
            max_backoff_ms: 1,
            backoff_multiplier: 1.0,
            jitter_factor: 0.0,
        };
        router
    }

    async fn statuses(router: &Router, n: usize) -> Vec<StatusCode> {
        let request: CompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "prompt": "test", "max_tokens": 2
        }))
        .unwrap();
        let mut out = Vec::new();
        for _ in 0..n {
            out.push(
                router
                    .route_typed_request(None, &request, "/v1/completions", None)
                    .await
                    .status(),
            );
        }
        out
    }

    fn counter() -> Arc<std::sync::atomic::AtomicU32> {
        Arc::new(std::sync::atomic::AtomicU32::new(0))
    }

    #[tokio::test]
    async fn a_prefill_busy_429_is_retried_once_on_another_worker() {
        let router = empty_router(true);
        let (busy, ok) = (counter(), counter());
        let servers = [
            spawn_worker(&router, StatusCode::OK, Some(PREFILL_BUSY), busy.clone()).await,
            spawn_worker(&router, StatusCode::OK, None, ok.clone()).await,
        ];
        // Round robin sends half the first attempts to the refusing worker.
        assert!(statuses(&router, 6).await.iter().all(|s| *s == StatusCode::OK));
        let busy = busy.load(std::sync::atomic::Ordering::Relaxed);
        assert!(busy >= 1, "the refusing worker was never tried");
        assert_eq!(ok.load(std::sync::atomic::Ordering::Relaxed), 6);
        for server in servers {
            server.abort();
        }
    }

    #[tokio::test]
    async fn without_the_flag_a_prefill_busy_429_reaches_the_client() {
        let router = empty_router(false);
        let busy = counter();
        let servers = [
            spawn_worker(&router, StatusCode::OK, Some(PREFILL_BUSY), busy.clone()).await,
            spawn_worker(&router, StatusCode::OK, None, counter()).await,
        ];
        let got = statuses(&router, 6).await;
        assert!(got.contains(&StatusCode::TOO_MANY_REQUESTS));
        assert_eq!(
            got.iter().filter(|s| **s == StatusCode::TOO_MANY_REQUESTS).count() as u32,
            busy.load(std::sync::atomic::Ordering::Relaxed)
        );
        for server in servers {
            server.abort();
        }
    }

    #[tokio::test]
    async fn other_429s_are_never_retried() {
        let router = empty_router(true);
        let limited = counter();
        let servers = [
            spawn_worker(&router, StatusCode::OK, Some("rate_limited"), limited.clone()).await,
            spawn_worker(&router, StatusCode::OK, None, counter()).await,
        ];
        let got = statuses(&router, 6).await;
        assert_eq!(
            got.iter().filter(|s| **s == StatusCode::TOO_MANY_REQUESTS).count() as u32,
            limited.load(std::sync::atomic::Ordering::Relaxed)
        );
        assert!(got.contains(&StatusCode::TOO_MANY_REQUESTS));
        for server in servers {
            server.abort();
        }
    }

    #[tokio::test]
    async fn a_second_refusal_or_a_lone_worker_returns_the_429() {
        // Every worker refuses: one retry, then the 429 goes back.
        let router = empty_router(true);
        let (a, b) = (counter(), counter());
        let servers = [
            spawn_worker(&router, StatusCode::OK, Some(PREFILL_BUSY), a.clone()).await,
            spawn_worker(&router, StatusCode::OK, Some(PREFILL_BUSY), b.clone()).await,
        ];
        let got = statuses(&router, 2).await;
        assert!(got.iter().all(|s| *s == StatusCode::TOO_MANY_REQUESTS));
        let attempts =
            a.load(std::sync::atomic::Ordering::Relaxed) + b.load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(attempts, 4, "each request tries both workers once");
        for server in servers {
            server.abort();
        }

        // One worker: nothing untried, so no retry.
        let router = empty_router(true);
        let lone = counter();
        let server = spawn_worker(&router, StatusCode::OK, Some(PREFILL_BUSY), lone.clone()).await;
        assert_eq!(statuses(&router, 1).await, vec![StatusCode::TOO_MANY_REQUESTS]);
        assert_eq!(lone.load(std::sync::atomic::Ordering::Relaxed), 1);
        server.abort();
    }

    #[tokio::test]
    async fn test_retry_keeps_the_first_admitted_backend_model() {
        let router = create_test_regular_router();
        for (id, _) in router.worker_registry.get_all_with_ids() {
            router.worker_registry.remove(&id);
        }
        let mut servers = Vec::new();
        let mut ids = std::collections::HashMap::new();
        for model in ["old", "new"] {
            let backend = axum::Router::new().route(
                "/v1/completions",
                axum::routing::post(move |Json(body): Json<serde_json::Value>| async move {
                    if body["model"] != model {
                        return (
                            StatusCode::BAD_REQUEST,
                            Json(serde_json::json!({"error": "wrong model"})),
                        );
                    }
                    (StatusCode::OK, Json(serde_json::json!({"model": model})))
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            servers.push(tokio::spawn(async move {
                axum::serve(listener, backend).await.unwrap();
            }));
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(&url)
                    .labels(std::collections::HashMap::from([(
                        "model_id".into(),
                        model.into(),
                    )]))
                    .build(),
            );
            ids.insert(model.to_string(), router.worker_registry.register(worker));
        }
        let request: CompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "public", "prompt": "test", "max_tokens": 2
        }))
        .unwrap();
        let backends = vec!["old".to_string(), "new".to_string()];
        let pinned = std::sync::Mutex::new(None);
        let response = router
            .route_typed_request_once(
                None,
                &request,
                "/v1/completions",
                Some("public"),
                Some(&backends),
                &pinned,
                false,
                "test",
                &[],
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 4096).await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let selected = pinned.lock().unwrap().clone().unwrap();
        assert_eq!(body["model"], selected);
        router.worker_registry.begin_drain(&ids[&selected]).unwrap();
        // A retry must fail rather than move the same request to another model.
        let response = router
            .route_typed_request_once(
                None,
                &request,
                "/v1/completions",
                Some("public"),
                Some(&backends),
                &pinned,
                false,
                "test",
                &[],
            )
            .await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        // A distinct request can still use the other backend group.
        let response = router
            .route_typed_request_once(
                None,
                &request,
                "/v1/completions",
                Some("public"),
                Some(&backends),
                &std::sync::Mutex::new(None),
                false,
                "test",
                &[],
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        for server in servers {
            server.abort();
        }
    }

    #[tokio::test]
    async fn test_withdrawal_preserves_an_open_http_response_stream() {
        use futures::StreamExt;
        let (sender, receiver) =
            tokio::sync::mpsc::channel::<Result<bytes::Bytes, std::io::Error>>(4);
        let receiver = Arc::new(std::sync::Mutex::new(Some(receiver)));
        let backend = axum::Router::new().route(
            "/v1/completions",
            axum::routing::post(move || {
                let receiver = receiver.lock().unwrap().take().unwrap();
                async move {
                    Response::new(Body::from_stream(
                        tokio_stream::wrappers::ReceiverStream::new(receiver),
                    ))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            axum::serve(listener, backend).await.unwrap();
        });
        let router = create_test_regular_router();
        for (id, _) in router.worker_registry.get_all_with_ids() {
            router.worker_registry.remove(&id);
        }
        let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(&url).build());
        let id = router.worker_registry.register(worker);
        let request: CompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model", "prompt": "test", "stream": true, "max_tokens": 2
        }))
        .unwrap();
        sender
            .send(Ok(bytes::Bytes::from_static(b"data: first\n\n")))
            .await
            .unwrap();
        let response = router
            .route_typed_request_once(
                None,
                &request,
                "/v1/completions",
                None,
                None,
                &std::sync::Mutex::new(None),
                true,
                "test",
                &[],
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(router.worker_registry.begin_drain(&id).unwrap().1, 1);
        assert!(!router.worker_registry.finish_drain(&id));
        let mut stream = response.into_body().into_data_stream();
        assert_eq!(
            stream.next().await.unwrap().unwrap(),
            bytes::Bytes::from_static(b"data: first\n\n")
        );
        sender
            .send(Ok(bytes::Bytes::from_static(b"data: second\n\n")))
            .await
            .unwrap();
        assert_eq!(
            stream.next().await.unwrap().unwrap(),
            bytes::Bytes::from_static(b"data: second\n\n")
        );
        assert_eq!(router.worker_registry.drain_status(&id).unwrap().1, 1);
        drop(sender);
        assert!(stream.next().await.is_none());
        drop(stream);
        assert_eq!(router.worker_registry.drain_status(&id).unwrap().1, 0);
        assert!(router.worker_registry.finish_drain(&id));
        server.abort();
    }

    fn create_test_regular_router() -> Router {
        // Create registries
        let worker_registry = Arc::new(WorkerRegistry::new());
        let policy_registry = Arc::new(PolicyRegistry::new(
            crate::config::types::PolicyConfig::RoundRobin,
        ));

        // Register test workers
        let worker1 = BasicWorkerBuilder::new("http://worker1:8080")
            .worker_type(WorkerType::Regular)
            .build();
        let worker2 = BasicWorkerBuilder::new("http://worker2:8080")
            .worker_type(WorkerType::Regular)
            .build();
        worker_registry.register(Arc::new(worker1));
        worker_registry.register(Arc::new(worker2));

        Router {
            worker_registry,
            policy_registry,
            dp_aware: false,
            client: Client::new(),
            retry_config: RetryConfig::default(),
            enable_igw: false,
            retry_prefill_busy: false,
        }
    }

    fn create_test_unhealthy_router() -> Router {
        let router = create_test_regular_router();
        let workers = router.worker_registry.get_all();
        workers[0].set_healthy(false);
        router
    }

    #[test]
    fn test_router_get_worker_urls_regular() {
        let router = create_test_regular_router();
        let workers = router.worker_registry.get_all();
        let urls: Vec<String> = workers.iter().map(|w| w.url().to_string()).collect();

        assert_eq!(urls.len(), 2);
        assert!(urls.contains(&"http://worker1:8080".to_string()));
        assert!(urls.contains(&"http://worker2:8080".to_string()));
    }

    #[test]
    fn test_select_first_worker_regular() {
        let router = create_test_regular_router();
        let result = router.select_first_worker();

        assert!(result.is_ok());
        let url = result.unwrap();
        // DashMap doesn't guarantee order, so just check we get one of the workers
        assert!(url == "http://worker1:8080" || url == "http://worker2:8080");
    }

    #[test]
    fn test_select_first_worker_with_unhealthy_worker() {
        let router = create_test_unhealthy_router();
        let result = router.select_first_worker();

        assert!(result.is_ok());
        let url = result.unwrap();

        let worker = router.worker_registry.get_by_url(&url).unwrap();
        assert!(worker.is_healthy());
    }
}
