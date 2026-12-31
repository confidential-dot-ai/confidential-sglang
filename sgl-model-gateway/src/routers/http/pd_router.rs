use std::{
    borrow::Cow,
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use async_trait::async_trait;
use axum::{
    body::Body,
    extract::Request,
    http::{
        header::{CONTENT_LENGTH, CONTENT_TYPE},
        HeaderMap, HeaderValue, StatusCode,
    },
    response::{IntoResponse, Response},
};
use futures_util::StreamExt;
use memchr::memmem;
use reqwest::Client;
use serde::Serialize;
use serde_json::{json, Value};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tracing::{debug, error, info, warn};

use super::{
    decode_gate::{DecodeGate, DecodeSlot},
    pd_types::api_path,
};
use crate::{
    config::types::RetryConfig,
    core::{
        is_retryable_status, HashRing, RetryExecutor, Worker, WorkerLoadGuard, WorkerRegistry,
        WorkerType, UNKNOWN_MODEL_ID,
    },
    observability::{
        events::{self, Event},
        metrics::{bool_to_static_str, metrics_labels, Metrics},
        otel_trace::inject_trace_context_http,
    },
    policies::{LoadBalancingPolicy, PolicyRegistry, SelectWorkerInfo},
    protocols::{
        chat::ChatCompletionRequest,
        classify::ClassifyRequest,
        common::{GenerationRequest, InputIds, StringOrArray},
        completion::CompletionRequest,
        embedding::EmbeddingRequest,
        generate::GenerateRequest,
        messages::CreateMessageRequest,
        rerank::RerankRequest,
        responses::ResponsesRequest,
    },
    routers::{
        error,
        grpc::utils::{error_type_from_status, route_to_endpoint},
        header_utils,
        streaming_utils::BreakerTrackedStream,
        RouterTrait,
    },
};

/// Prefill's verdict for a stream that relays decode before prefill's
/// response has finished: `Ok` once its body is drained, else the failure.
type PrefillCompletion = Pin<Box<dyn Future<Output = Result<(), PrefillStreamFailure>> + Send>>;

/// The decode half of a dual dispatch: the decode worker, its load guard and
/// its send result, or the error response when decode was never sent.
type DecodeLeg = Result<
    (
        Arc<dyn Worker>,
        WorkerLoadGuard,
        Result<reqwest::Response, reqwest::Error>,
    ),
    Response,
>;

struct PrefillStreamFailure {
    status: StatusCode,
    message: String,
    /// Breaker verdict for prefill: a 4xx is the client's fault, not the worker's.
    worker_ok: bool,
}

/// Worker label that ties a prefill worker to its decode worker. Service
/// discovery sets it to the pod name for a pod that serves both roles
/// (`sglang.ai/prefill-port` and `sglang.ai/decode-port` annotations); a
/// worker added through the API may set it too. Workers without it are
/// unpaired and select as before.
pub const PD_PAIR_LABEL: &str = "pd_pair";

/// `Retry-After` on a 429 the prefill engine returns when it sheds load.
const PREFILL_BUSY_RETRY_AFTER_SECONDS: u64 = 5;

/// How long a decode 5xx waits for prefill's own response. A prefill that drops
/// a request (an admission refusal, a queue timeout) fails its decode room too,
/// and decode's 500 usually reaches the router before prefill's 429 does.
/// Arbitrary; one prefill scheduler step is well under it.
const PREFILL_VERDICT_GRACE: Duration = Duration::from_secs(2);

/// True when an SSE chunk holds only comments (keep-alives) and blank lines,
/// i.e. no event a client could act on. A chunk that splits a line counts as
/// data, so the caller relays rather than holds it.
fn is_sse_comment_only(chunk: &[u8]) -> bool {
    chunk
        .split(|&c| c == b'\n')
        .all(|line| matches!(line, [] | [b'\r'] | [b':', ..]))
        && chunk.last().is_none_or(|&c| c == b'\n')
}

pub(crate) fn pd_pair_of(worker: &dyn Worker) -> Option<&str> {
    worker
        .metadata()
        .labels
        .get(PD_PAIR_LABEL)
        .map(String::as_str)
}

/// Prefill workers a request may use: unpaired ones, and paired ones whose
/// own decode worker is available.
fn pair_prefill_candidates(
    prefills: Vec<Arc<dyn Worker>>,
    decodes: &[Arc<dyn Worker>],
) -> Vec<Arc<dyn Worker>> {
    prefills
        .into_iter()
        .filter(|p| match pd_pair_of(p.as_ref()) {
            None => true,
            Some(pair) => decodes
                .iter()
                .any(|d| d.is_available() && pd_pair_of(d.as_ref()) == Some(pair)),
        })
        .collect()
}

/// Decode workers for a selected prefill: its peer when it is paired, and
/// only unpaired decode workers when it is not.
fn pair_decode_candidates(
    decodes: Vec<Arc<dyn Worker>>,
    prefill: &dyn Worker,
) -> Vec<Arc<dyn Worker>> {
    let pair = pd_pair_of(prefill);
    decodes
        .into_iter()
        .filter(|d| pd_pair_of(d.as_ref()) == pair)
        .collect()
}

#[derive(Debug)]
pub struct PDRouter {
    pub worker_registry: Arc<WorkerRegistry>,
    pub policy_registry: Arc<PolicyRegistry>,
    pub client: Client,
    pub retry_config: RetryConfig,
    pub api_key: Option<String>,
    pub enable_igw: bool,
    pub decode_gate: Option<Arc<DecodeGate>>,
    pub request_timeout: Duration,
    /// Renders and tokenizes chats as the engine does (`--input-ids-tokenizer-dir`).
    pub prompt_encoder: Option<Arc<sgl_prompt_ids::PromptEncoder>>,
    /// `--prefill-busy-keep-affinity`.
    pub prefill_busy_keep_affinity: bool,
}

struct PreparedWorkerRequest<'a> {
    endpoint_url: String,
    body: Cow<'a, Value>,
}

#[derive(Clone)]
struct PDRequestContext<'a> {
    route: &'static str,
    batch_size: Option<usize>,
    is_stream: bool,
    return_logprob: bool,
    request_text: Option<String>,
    model_id: Option<&'a str>,
    headers: Option<HeaderMap>,
    /// Prompt ids rendered here, sent to both workers as `input_ids` so neither
    /// renders nor tokenizes the chat again.
    input_ids: Option<Arc<Vec<u32>>>,
}

/// Marker placed on a `Response` by paths inside
/// `execute_dual_dispatch_internal` that have already recorded prefill and
/// decode breaker outcomes against the workers' actual per-side results
/// (rather than the final response status). The outer dispatcher reads this
/// and skips its own status-based `record_outcome` calls so a decode-only
/// transport failure can't be misattributed to a healthy prefill.
#[derive(Clone, Copy)]
struct BreakerOutcomesRecorded;

/// Response extension: the prefill at this URL refused the request with 429
/// (its admission deadline or queue limit). Another prefill of the pair may
/// still have room, so the request is retried once there.
#[derive(Clone)]
struct PrefillRefused(String);

/// Available prefills that have not refused this request.
fn unrefused(workers: &[Arc<dyn Worker>], refused: &[String]) -> Vec<Arc<dyn Worker>> {
    workers
        .iter()
        .filter(|w| w.is_available() && !refused.iter().any(|url| url == w.url()))
        .cloned()
        .collect()
}

/// Candidates without the prefills that already refused this request; all of
/// them when no available candidate is left.
fn without_refused(workers: Vec<Arc<dyn Worker>>, refused: &[String]) -> Vec<Arc<dyn Worker>> {
    if refused.is_empty() {
        return workers;
    }
    let rest = unrefused(&workers, refused);
    if rest.is_empty() {
        workers
    } else {
        rest
    }
}

impl PDRouter {
    fn worker_endpoint_url(worker: &dyn Worker, endpoint: &str) -> String {
        api_path(worker.base_url(), endpoint)
    }

    async fn proxy_to_first_prefill_worker(
        &self,
        endpoint: &str,
        headers: Option<Vec<(String, String)>>,
    ) -> Response {
        let workers = self.worker_registry.get_prefill_workers();

        if let Some(worker) = workers.first() {
            self.proxy_to_worker(worker.as_ref(), endpoint, headers)
                .await
        } else {
            error::service_unavailable("no_prefill_servers", "No prefill servers available")
        }
    }

    async fn proxy_to_worker(
        &self,
        worker: &dyn Worker,
        endpoint: &str,
        headers: Option<Vec<(String, String)>>,
    ) -> Response {
        let url = Self::worker_endpoint_url(worker, endpoint);
        let mut request_builder = self.client.get(&url);

        if let Some(headers) = headers {
            for (name, value) in headers {
                request_builder = request_builder.header(name, value);
            }
        }

        match request_builder.send().await {
            Ok(res) if res.status().is_success() => {
                let response_headers = header_utils::preserve_response_headers(res.headers());

                match res.bytes().await {
                    Ok(body) => {
                        let mut response = Response::new(Body::from(body));
                        *response.status_mut() = StatusCode::OK;
                        *response.headers_mut() = response_headers;
                        response
                    }
                    Err(e) => {
                        error!(
                            ci_event = "worker_response_read_failed",
                            "Worker response read failed"
                        );
                        error::internal_error(
                            "read_response_body_failed",
                            format!("Failed to read response body: {}", e),
                        )
                    }
                }
            }
            Ok(res) => {
                let status = StatusCode::from_u16(res.status().as_u16())
                    .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                // Use the status code to determine which error function to use
                match status {
                    StatusCode::BAD_REQUEST => error::bad_request(
                        "server_bad_request",
                        format!("Server returned status: {}", res.status()),
                    ),
                    StatusCode::NOT_FOUND => error::not_found(
                        "server_not_found",
                        format!("Server returned status: {}", res.status()),
                    ),
                    StatusCode::INTERNAL_SERVER_ERROR => error::internal_error(
                        "server_internal_error",
                        format!("Server returned status: {}", res.status()),
                    ),
                    StatusCode::SERVICE_UNAVAILABLE => error::service_unavailable(
                        "server_unavailable",
                        format!("Server returned status: {}", res.status()),
                    ),
                    StatusCode::BAD_GATEWAY => error::bad_gateway(
                        "server_bad_gateway",
                        format!("Server returned status: {}", res.status()),
                    ),
                    _ => error::internal_error(
                        "server_error",
                        format!("Server returned status: {}", res.status()),
                    ),
                }
            }
            Err(e) => {
                error!(ci_event = "worker_proxy_failed", "Worker proxy failed");
                error::internal_error(
                    "proxy_request_failed",
                    format!("Failed to proxy request: {}", e),
                )
            }
        }
    }

    pub async fn new(ctx: &Arc<crate::app_context::AppContext>) -> Result<Self, String> {
        Ok(PDRouter {
            worker_registry: Arc::clone(&ctx.worker_registry),
            policy_registry: Arc::clone(&ctx.policy_registry),
            client: ctx.client.clone(),
            retry_config: ctx.router_config.effective_retry_config(),
            api_key: ctx.router_config.api_key.clone(),
            enable_igw: ctx.router_config.enable_igw,
            decode_gate: ctx
                .router_config
                .decode_dispatch_limit
                .map(|limit| Arc::new(DecodeGate::new(limit))),
            request_timeout: Duration::from_secs(ctx.router_config.request_timeout_secs),
            prefill_busy_keep_affinity: ctx.router_config.prefill_busy_keep_affinity,
            prompt_encoder: match &ctx.router_config.input_ids_tokenizer_dir {
                Some(dir) => {
                    let encoder = sgl_prompt_ids::PromptEncoder::load(
                        dir,
                        ctx.router_config.input_ids_model_id.as_deref().unwrap_or(dir),
                        ctx.router_config.input_ids_tokenizer_fast,
                        ctx.router_config.input_ids_l1_cache_mb,
                    )
                    .map_err(|e| format!("input_ids tokenizer {dir}: {e:#}"))?;
                    // The renderer reads these from this process's environment;
                    // they must match the workers' or the ids differ.
                    let env = |k: &str| std::env::var(k).unwrap_or_else(|_| "<unset>".to_string());
                    info!(
                        dir = %dir,
                        default_thinking = %env("SGLANG_DEFAULT_THINKING"),
                        dsv41_reasoning_effort = %env("SGLANG_DSV41_REASONING_EFFORT"),
                        dsv4_reasoning_effort = %env("SGLANG_DSV4_REASONING_EFFORT"),
                        "forwarding chat input_ids rendered by this router; these render \
                         defaults must match the workers'"
                    );
                    Some(Arc::new(encoder))
                }
                None => None,
            },
        })
    }

    fn handle_server_selection_error(error: String) -> Response {
        error!(
            ci_event = "pair_selection_failed",
            "PD pair selection failed"
        );
        error::service_unavailable(
            "server_selection_failed",
            format!("No available servers: {}", error),
        )
    }

    fn handle_serialization_error(_error: impl std::fmt::Display) -> Response {
        error!(
            ci_event = "request_serialization_failed",
            "Request serialization failed"
        );
        error::internal_error("serialization_failed", "Failed to serialize request")
    }

    fn get_generate_batch_size(req: &GenerateRequest) -> Option<usize> {
        // GenerateRequest doesn't support batch via arrays, only via input_ids
        if let Some(InputIds::Batch(batches)) = &req.input_ids {
            if !batches.is_empty() {
                return Some(batches.len());
            }
        }
        None
    }

    fn get_chat_batch_size(req: &ChatCompletionRequest) -> Option<usize> {
        if let Some(n) = req.n {
            if n > 1 {
                return Some(n as usize);
            }
        }
        None
    }

    /// The chat's prompt ids, rendered and encoded as the engine would, or None
    /// when the engine must render it: media or other non-text parts, or a
    /// request the renderer refuses (for example an integer reasoning budget).
    /// The workers receive this same typed request re-serialized, so the router
    /// renders exactly the body they would.
    async fn chat_input_ids(
        encoder: &Arc<sgl_prompt_ids::PromptEncoder>,
        body: &ChatCompletionRequest,
    ) -> Option<Arc<Vec<u32>>> {
        let value = serde_json::to_value(body).ok()?;
        if Self::has_non_text_parts(&value) {
            Metrics::record_input_ids_forwarding("media_or_parts");
            return None;
        }
        // The L1 prefix cache is shared by all requests; a chat that sets a
        // cache_salt asks not to share caches, so it encodes without it.
        let cacheable = body.cache_salt.is_none();
        let encoder = Arc::clone(encoder);
        let started = Instant::now();
        let encoded =
            tokio::task::spawn_blocking(move || encoder.encode(&value, cacheable)).await;
        match encoded {
            Ok(Ok(ids)) => {
                Metrics::record_input_ids_forwarding("forwarded");
                Metrics::record_input_ids_encode(started.elapsed());
                Some(Arc::new(ids))
            }
            Ok(Err(e)) => {
                debug!(error = %format!("{e:#}"), "chat render for input_ids failed; the engine renders it");
                Metrics::record_input_ids_forwarding("render_failed");
                None
            }
            Err(_) => {
                Metrics::record_input_ids_forwarding("render_failed");
                None
            }
        }
    }

    fn has_non_text_parts(value: &Value) -> bool {
        value["messages"].as_array().is_some_and(|messages| {
            messages.iter().any(|message| {
                message["content"]
                    .as_array()
                    .is_some_and(|parts| parts.iter().any(|part| part["type"] != "text"))
            })
        })
    }

    fn get_completion_batch_size(req: &CompletionRequest) -> Option<usize> {
        if let StringOrArray::Array(arr) = &req.prompt {
            if !arr.is_empty() {
                return Some(arr.len());
            }
        }
        None
    }

    // Static key strings to avoid per-request allocations
    const BOOTSTRAP_HOST_KEY: &'static str = "bootstrap_host";
    const BOOTSTRAP_PORT_KEY: &'static str = "bootstrap_port";
    const BOOTSTRAP_ROOM_KEY: &'static str = "bootstrap_room";
    const DISAGG_PREFILL_DP_RANK_KEY: &'static str = "disagg_prefill_dp_rank";

    fn inject_bootstrap_into_value(
        mut original: Value,
        prefill_worker: &dyn Worker,
        batch_size: Option<usize>,
    ) -> Result<Value, String> {
        let obj = original
            .as_object_mut()
            .ok_or_else(|| "Request must be a JSON object".to_string())?;

        if let Some(n) = batch_size {
            let mut hosts = Vec::with_capacity(n);
            let mut ports = Vec::with_capacity(n);
            let mut rooms = Vec::with_capacity(n);
            for _ in 0..n {
                hosts.push(prefill_worker.bootstrap_host());
                ports.push(prefill_worker.bootstrap_port());
                rooms.push(super::pd_types::generate_room_id());
            }
            // Use static string keys to avoid per-request allocations
            obj.insert(
                Self::BOOTSTRAP_HOST_KEY.to_string(),
                Value::Array(hosts.into_iter().map(Value::from).collect()),
            );
            obj.insert(
                Self::BOOTSTRAP_PORT_KEY.to_string(),
                Value::Array(
                    ports
                        .into_iter()
                        .map(|p| match p {
                            Some(v) => Value::from(v),
                            None => Value::Null,
                        })
                        .collect(),
                ),
            );
            obj.insert(
                Self::BOOTSTRAP_ROOM_KEY.to_string(),
                Value::Array(rooms.into_iter().map(Value::from).collect()),
            );
        } else {
            // Use static string keys to avoid per-request allocations
            obj.insert(
                Self::BOOTSTRAP_HOST_KEY.to_string(),
                Value::from(prefill_worker.bootstrap_host()),
            );
            obj.insert(
                Self::BOOTSTRAP_PORT_KEY.to_string(),
                match prefill_worker.bootstrap_port() {
                    Some(v) => Value::from(v),
                    None => Value::Null,
                },
            );
            obj.insert(
                Self::BOOTSTRAP_ROOM_KEY.to_string(),
                Value::from(super::pd_types::generate_room_id()),
            );
        }
        Ok(original)
    }

    fn inject_prefill_dp_rank_for_decode<'a>(
        decode_request: Cow<'a, Value>,
        prefill_worker: &dyn Worker,
    ) -> Result<Cow<'a, Value>, String> {
        let Some(prefill_dp_rank) = prefill_worker.dp_rank() else {
            return Ok(decode_request);
        };

        let mut decode_request = decode_request.into_owned();
        let Some(obj) = decode_request.as_object_mut() else {
            return Err(
                "Failed to insert disagg_prefill_dp_rank because request body is not an object"
                    .to_string(),
            );
        };

        obj.insert(
            Self::DISAGG_PREFILL_DP_RANK_KEY.to_string(),
            Value::from(prefill_dp_rank as u64),
        );
        Ok(Cow::Owned(decode_request))
    }

    async fn prepare_worker_request<'a>(
        route: &'static str,
        worker: &dyn Worker,
        json_request: Cow<'a, Value>,
    ) -> Result<PreparedWorkerRequest<'a>, String> {
        let body = if worker.is_dp_aware() {
            Cow::Owned(
                worker
                    .prepare_request(json_request.into_owned())
                    .await
                    .map_err(|err| {
                        format!(
                            "Failed to prepare request for worker {}: {}",
                            worker.url(),
                            err
                        )
                    })?,
            )
        } else {
            json_request
        };

        Ok(PreparedWorkerRequest {
            endpoint_url: Self::worker_endpoint_url(worker, route),
            body,
        })
    }

    #[cfg(test)]
    async fn prepare_pd_worker_requests<'a>(
        route: &'static str,
        json_request: &'a Value,
        prefill: &dyn Worker,
        decode: &dyn Worker,
    ) -> Result<(PreparedWorkerRequest<'a>, PreparedWorkerRequest<'a>), String> {
        let prefill_request =
            Self::prepare_worker_request(route, prefill, Cow::Borrowed(json_request)).await?;
        let decode_json_request =
            Self::inject_prefill_dp_rank_for_decode(Cow::Borrowed(json_request), prefill)?;
        let decode_request =
            Self::prepare_worker_request(route, decode, decode_json_request).await?;

        Ok((prefill_request, decode_request))
    }

    async fn execute_dual_dispatch<T: Serialize + Clone>(
        &self,
        headers: Option<&HeaderMap>,
        original_request: &T,
        context: PDRequestContext<'_>,
    ) -> Response {
        let start_time = Instant::now();

        let route = context.route;
        let model = context.model_id.unwrap_or(UNKNOWN_MODEL_ID);
        let endpoint = route_to_endpoint(route);

        // Record request start (Layer 2)
        Metrics::record_router_request(
            metrics_labels::ROUTER_HTTP,
            metrics_labels::BACKEND_PD,
            metrics_labels::CONNECTION_HTTP,
            model,
            endpoint,
            bool_to_static_str(context.is_stream),
        );
        // Clone request once outside the retry loop, then use Arc to share across attempts
        // This avoids O(retries) clones by sharing the same data
        let shared_request = Arc::new(original_request.clone());
        // Prefills that refused this request with 429; a retry picks another.
        let refused: Arc<Mutex<Vec<String>>> = Arc::default();
        // The prefill of the latest attempt (it ran the request if that succeeded).
        let last_prefill: Arc<Mutex<Option<String>>> = Arc::default();
        let effective_model_id = if self.enable_igw { context.model_id } else { None };
        // Affinity is the routing key's (manual policy): headers are enough.
        let affinity_headers = context.headers.clone();
        let affinity_info = || SelectWorkerInfo {
            headers: affinity_headers.as_ref(),
            ..Default::default()
        };
        let response = RetryExecutor::execute_response_with_retry(
            &self.retry_config,
            {
                let refused = Arc::clone(&refused);
                let last_prefill = Arc::clone(&last_prefill);
                move |attempt: u32| {
                    // Clone Arc (cheap reference count increment) instead of cloning the entire request
                    let shared_request = Arc::clone(&shared_request);
                    let context = context.clone();
                    let refused = Arc::clone(&refused);
                    let last_prefill = Arc::clone(&last_prefill);
                    async move {
                        let request_text = context.request_text.as_deref();
                        let skip = refused.lock().map(|r| r.clone()).unwrap_or_default();
                        let selected = if self.decode_gate.is_some() {
                            self.select_worker(
                                request_text,
                                context.model_id,
                                context.headers.as_ref(),
                                false,
                                None,
                                &skip,
                            )
                            .await
                            .map(|prefill| (prefill, None))
                        } else {
                            self.select_pd_pair_excluding(
                                request_text,
                                context.model_id,
                                context.headers.as_ref(),
                                &skip,
                            )
                            .await
                            .map(|(prefill, decode)| (prefill, Some(decode)))
                        };
                        let (prefill, decode) = match selected {
                            Ok(pair) => pair,
                            Err(e) => {
                                return Self::handle_server_selection_error(e);
                            }
                        };

                        if let Ok(mut last) = last_prefill.lock() {
                            *last = Some(prefill.url().to_string());
                        }
                        debug!(
                            "PD retry attempt {} using prefill={} decode={:?}",
                            attempt,
                            prefill.url(),
                            decode.as_ref().map(|d| d.url())
                        );

                        let mut json_request = match serde_json::to_value(shared_request.as_ref()) {
                            Ok(v) => v,
                            Err(e) => return Self::handle_serialization_error(e),
                        };
                        // ResponsesRequest serializes an absent stream as null, which SRT rejects.
                        if context.route == "/v1/responses" {
                            json_request["stream"] = Value::Bool(context.is_stream);
                        }

                        json_request = match Self::inject_bootstrap_into_value(
                            json_request,
                            prefill.as_ref(),
                            context.batch_size,
                        ) {
                            Ok(v) => v,
                            Err(e) => return Self::handle_serialization_error(e),
                        };
                        if let (Some(ids), Some(obj)) =
                            (&context.input_ids, json_request.as_object_mut())
                        {
                            obj.insert("input_ids".to_string(), json!(ids.as_slice()));
                        }

                        let ctx_is_stream = context.is_stream;
                        let (response, decode) = self
                            .execute_dual_dispatch_internal(
                                headers,
                                json_request,
                                context,
                                Arc::clone(&prefill),
                                decode,
                                start_time,
                            )
                            .await;

                        let status = response.status();
                        let outcomes_already_recorded = response
                            .extensions()
                            .get::<BreakerOutcomesRecorded>()
                            .is_some();
                        if !outcomes_already_recorded {
                            let not_error = status.is_success() || status.is_client_error();
                            // Prefill is always non-streaming and fully read before
                            // we get here, so its outcome is final.
                            prefill.record_outcome(not_error);
                            // Decode for a streaming request is still mid-flight at
                            // this point; the `BreakerTrackedStream` wrapped around
                            // its byte stream records the outcome on drop. Skip the
                            // eager success record to avoid masking "200-then-broken"
                            // decode workers.
                            if let (false, Some(decode)) = (ctx_is_stream, &decode) {
                                decode.record_outcome(not_error);
                            }
                        }

                        // Record worker errors for server errors (5xx)
                        if status.is_server_error() {
                            let error_type = error_type_from_status(status);
                            Metrics::record_worker_error(
                                metrics_labels::WORKER_PREFILL,
                                metrics_labels::CONNECTION_HTTP,
                                error_type,
                            );
                            Metrics::record_worker_error(
                                metrics_labels::WORKER_DECODE,
                                metrics_labels::CONNECTION_HTTP,
                                error_type,
                            );
                        }

                        if let Some(PrefillRefused(url)) = response.extensions().get() {
                            if let Ok(mut r) = refused.lock() {
                                r.push(url.clone());
                            }
                        }
                        response
                    }
                }
            },
            |res, _attempt| {
                if is_retryable_status(res.status()) {
                    return true;
                }
                let Some(PrefillRefused(url)) = res.extensions().get::<PrefillRefused>() else {
                    return false;
                };
                // A request whose cache is on the refusing prefill would start cold
                // on the other one, and its next turn would come back here.
                if self.prefill_busy_keep_affinity
                    && self
                        .policy_registry
                        .get_prefill_policy()
                        .holds_affinity(url, &affinity_info())
                {
                    Metrics::record_pd_prefill_refused("kept_affinity");
                    return false;
                }
                let retry = refused
                    .lock()
                    .map_or(false, |r| self.has_unrefused_prefill(effective_model_id, &r));
                if retry && self.prefill_busy_keep_affinity {
                    Metrics::record_pd_prefill_refused("retried");
                }
                retry
            },
            |delay, attempt| {
                // Layer 3 worker metrics (PD mode uses both prefill and decode workers)
                Metrics::record_worker_retry(metrics_labels::WORKER_PREFILL, endpoint);
                Metrics::record_worker_retry(metrics_labels::WORKER_DECODE, endpoint);
                Metrics::record_worker_retry_backoff(attempt, delay);
            },
            || {
                Metrics::record_worker_retries_exhausted(metrics_labels::WORKER_PREFILL, endpoint);
                Metrics::record_worker_retries_exhausted(metrics_labels::WORKER_DECODE, endpoint);
            },
        )
        .await;

        // The prefill that completed the request holds its KV: the next turn goes
        // there (after a rescue, that is the other prefill).
        if self.prefill_busy_keep_affinity && response.status().is_success() {
            if let Some(url) = last_prefill.lock().ok().and_then(|last| last.clone()) {
                self.policy_registry
                    .get_prefill_policy()
                    .move_affinity(&url, &affinity_info());
                if refused.lock().map_or(false, |r| !r.is_empty()) {
                    Metrics::record_pd_prefill_refused("rescued");
                }
            }
        }

        // Record Layer 2 metrics
        let duration = start_time.elapsed();
        if response.status().is_success() {
            Metrics::record_router_duration(
                metrics_labels::ROUTER_HTTP,
                metrics_labels::BACKEND_PD,
                metrics_labels::CONNECTION_HTTP,
                model,
                endpoint,
                duration,
            );
        } else if !is_retryable_status(response.status()) {
            Metrics::record_router_error(
                metrics_labels::ROUTER_HTTP,
                metrics_labels::BACKEND_PD,
                metrics_labels::CONNECTION_HTTP,
                model,
                endpoint,
                error_type_from_status(response.status()),
            );
        }

        response
    }

    async fn handle_decode_error_response(
        &self,
        res: reqwest::Response,
        context: &PDRequestContext<'_>,
        prefill: Arc<dyn Worker>,
        decode: Arc<dyn Worker>,
    ) -> Response {
        let status = res.status();

        if context.is_stream {
            // Handle streaming error response
            let mut response_headers = header_utils::preserve_response_headers(res.headers());
            response_headers.remove(CONTENT_LENGTH);
            let error_payload = match res.bytes().await {
                Ok(error_body) => match serde_json::from_slice::<Value>(&error_body) {
                    Ok(error_json) => {
                        json!({ "message": error_json, "status": status.as_u16() })
                    }
                    Err(_) => {
                        let body_text = String::from_utf8_lossy(&error_body).to_string();
                        tracing::warn!(
                            ci_event = "worker_error_body_invalid_json",
                            role = "decode",
                            status = status.as_u16(),
                            "Worker error body is not JSON"
                        );
                        json!({ "message": body_text, "status": status.as_u16() })
                    }
                },
                Err(e) => {
                    json!({ "message": format!("Decode server error: {}", e), "status": status.as_u16() })
                }
            };

            let sse_data = format!("data: {}\n\n", json!({ "error": error_payload }));
            let error_stream = tokio_stream::once(Ok(axum::body::Bytes::from(sse_data)));

            self.create_streaming_response(
                error_stream,
                status,
                None,
                context.return_logprob,
                Some(response_headers),
                prefill,
                decode,
                None,
            )
        } else {
            // Handle non-streaming error response
            match res.bytes().await {
                Ok(error_body) => {
                    // Try to parse error message from body, fallback to status-based error
                    let error_message = if let Ok(error_json) =
                        serde_json::from_slice::<Value>(&error_body)
                    {
                        if let Some(msg) = error_json
                            .get("error")
                            .and_then(|e| e.get("message"))
                            .and_then(|m| m.as_str())
                        {
                            msg.to_string()
                        } else if let Some(msg) = error_json.get("message").and_then(|m| m.as_str())
                        {
                            msg.to_string()
                        } else {
                            String::from_utf8_lossy(&error_body).to_string()
                        }
                    } else {
                        String::from_utf8_lossy(&error_body).to_string()
                    };

                    let status_code = StatusCode::from_u16(status.as_u16())
                        .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                    match status_code {
                        StatusCode::BAD_REQUEST => {
                            error::bad_request("decode_bad_request", error_message)
                        }
                        StatusCode::NOT_FOUND => {
                            error::not_found("decode_not_found", error_message)
                        }
                        StatusCode::INTERNAL_SERVER_ERROR => {
                            error::internal_error("decode_internal_error", error_message)
                        }
                        StatusCode::SERVICE_UNAVAILABLE => {
                            error::service_unavailable("decode_unavailable", error_message)
                        }
                        StatusCode::BAD_GATEWAY => {
                            error::bad_gateway("decode_bad_gateway", error_message)
                        }
                        _ => error::internal_error("decode_error", error_message),
                    }
                }
                Err(e) => {
                    let error_message = format!("Decode server error: {}", e);
                    let status_code = StatusCode::from_u16(status.as_u16())
                        .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                    match status_code {
                        StatusCode::BAD_REQUEST => {
                            error::bad_request("decode_read_failed", error_message)
                        }
                        StatusCode::NOT_FOUND => {
                            error::not_found("decode_read_failed", error_message)
                        }
                        StatusCode::INTERNAL_SERVER_ERROR => {
                            error::internal_error("decode_read_failed", error_message)
                        }
                        StatusCode::SERVICE_UNAVAILABLE => {
                            error::service_unavailable("decode_read_failed", error_message)
                        }
                        StatusCode::BAD_GATEWAY => {
                            error::bad_gateway("decode_read_failed", error_message)
                        }
                        _ => error::internal_error("decode_read_failed", error_message),
                    }
                }
            }
        }
    }

    // Internal method that performs the actual dual dispatch (without retry logic)
    #[allow(clippy::too_many_arguments)]
    async fn execute_dual_dispatch_internal(
        &self,
        headers: Option<&HeaderMap>,
        json_request: Value,
        context: PDRequestContext<'_>,
        prefill: Arc<dyn Worker>,
        decode: Option<Arc<dyn Worker>>,
        _start_time: Instant,
    ) -> (Response, Option<Arc<dyn Worker>>) {
        // Count the request from dispatch so load-based policies see it before
        // upstream headers arrive; streaming responses attach their own guards.
        let _prefill_guard = WorkerLoadGuard::new(prefill.clone(), headers);

        let mut headers_with_trace = headers.cloned().unwrap_or_default();
        inject_trace_context_http(&mut headers_with_trace);
        let headers = Some(&headers_with_trace);

        let prepared_prefill = match Self::prepare_worker_request(
            context.route,
            prefill.as_ref(),
            Cow::Borrowed(&json_request),
        )
        .await
        {
            Ok(request) => request,
            Err(e) => {
                error!(
                    ci_event = "worker_request_prepare_failed",
                    "PD worker request preparation failed"
                );
                return (
                    error::internal_error("pd_request_preparation_failed", e),
                    None,
                );
            }
        };
        let prefill_request = self.build_post_with_headers(
            &self.client,
            &prepared_prefill.endpoint_url,
            &prepared_prefill.body,
            headers,
            false,
        );

        let slot = decode.is_none().then(DecodeSlot::default);
        let decode_leg = async {
            if let (Some(gate), Some(slot)) = (&self.decode_gate, &slot) {
                let admit = gate.admit(prefill.url(), slot);
                if tokio::time::timeout(self.request_timeout, admit)
                    .await
                    .is_err()
                {
                    return Err(error::create_error(
                        StatusCode::GATEWAY_TIMEOUT,
                        "decode_dispatch_timeout",
                        "Timed out waiting to dispatch the decode request",
                    ));
                }
            }
            let decode = match decode {
                Some(decode) => decode,
                None => self
                    .select_worker(
                        context.request_text.as_deref(),
                        context.model_id,
                        context.headers.as_ref(),
                        true,
                        Some(&prefill),
                        &[],
                    )
                    .await
                    .map_err(Self::handle_server_selection_error)?,
            };
            let decode_guard = WorkerLoadGuard::new(decode.clone(), headers);
            let prepared_decode = async {
                let body = Self::inject_prefill_dp_rank_for_decode(
                    Cow::Borrowed(&json_request),
                    prefill.as_ref(),
                )?;
                Self::prepare_worker_request(context.route, decode.as_ref(), body).await
            }
            .await
            .map_err(|e| {
                error!(
                    ci_event = "worker_request_prepare_failed",
                    role = "decode",
                    "PD worker request preparation failed"
                );
                error::internal_error("pd_request_preparation_failed", e)
            })?;
            let decode_request = self.build_post_with_headers(
                &self.client,
                &prepared_decode.endpoint_url,
                &prepared_decode.body,
                headers,
                false,
            );
            events::RequestPDSentEvent {
                prefill_url: prefill.url(),
                decode_url: decode.url(),
            }
            .emit();
            let result = decode_request.send().await;
            if let Some(slot) = &slot {
                slot.release();
            }
            Ok((decode, decode_guard, result))
        };

        // Run both in this handler task (not a detached tokio::spawn) so a client
        // disconnect cancels the pending decode request too, keeping the
        // upstream-cancel behavior from #19524.
        // Boxed so the early relay below can hand a still-pending prefill to
        // the stream task.
        let mut prefill_fut = Box::pin(prefill_request.send());
        tokio::pin!(decode_leg);

        let mut prefill_result: Option<Result<reqwest::Response, reqwest::Error>> = None;
        let mut decode_early = None;

        // A streaming request without logprobs needs nothing from prefill's
        // body, so relay decode once prefill can no longer refuse the request,
        // not after prefill's response; the stream task keeps driving prefill.
        // Decode's 2xx alone does not show that: past SGLANG_STREAM_KEEPALIVE_AFTER_S
        // it answers 200 with SSE keep-alives before its first token, and a later
        // prefill 429 could then only end the client's stream. So hold decode's
        // response until prefill answers (a PD prefill with admission on sends
        // 2xx only once admitted) or decode sends data.
        if context.is_stream && !context.return_logprob {
            loop {
                tokio::select! {
                    biased;
                    pr = &mut prefill_fut, if prefill_result.is_none() => {
                        let ok = matches!(&pr, Ok(r) if r.status().is_success());
                        prefill_result = Some(pr);
                        // Prefill resolved: free its decode dispatch slot, as below.
                        if let Some(slot) = &slot {
                            slot.release();
                        }
                        if !ok {
                            break;
                        }
                    }
                    leg = &mut decode_leg => {
                        match leg {
                            Ok((decode, _decode_guard, Ok(res))) if res.status().is_success() => {
                                let status = StatusCode::from_u16(res.status().as_u16())
                                    .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                                let response_headers =
                                    header_utils::preserve_response_headers(res.headers());
                                let mut body = res.bytes_stream();
                                let mut held: Vec<Result<bytes::Bytes, reqwest::Error>> =
                                    Vec::new();
                                while prefill_result.is_none() {
                                    tokio::select! {
                                        biased;
                                        pr = &mut prefill_fut => {
                                            prefill_result = Some(pr);
                                            if let Some(slot) = &slot {
                                                slot.release();
                                            }
                                        }
                                        chunk = body.next() => {
                                            let data = match &chunk {
                                                Some(Ok(b)) => !is_sse_comment_only(b),
                                                // An error or the end: nothing left to hold.
                                                _ => true,
                                            };
                                            if let Some(chunk) = chunk {
                                                held.push(chunk);
                                            }
                                            if data {
                                                break;
                                            }
                                        }
                                    }
                                }
                                if matches!(&prefill_result, Some(r) if !matches!(r, Ok(r) if r.status().is_success()))
                                {
                                    // Prefill refused or failed before decode sent
                                    // data: drop decode (closing its connection
                                    // aborts it) and answer prefill's status below.
                                    debug!(
                                        ci_event = "decode_stream_held_prefill_failed",
                                        held_chunks = held.len(),
                                        "Prefill failed while decode's stream was held"
                                    );
                                    drop(body);
                                    break;
                                }
                                events::RequestReceivedEvent {}.emit();
                                let completion = Self::prefill_completion(
                                    prefill_result,
                                    prefill_fut,
                                    prefill.url().to_string(),
                                );
                                let mut response = self.create_streaming_response(
                                    futures_util::stream::iter(held).chain(body),
                                    status,
                                    None,
                                    false,
                                    Some(response_headers),
                                    Arc::clone(&prefill),
                                    Arc::clone(&decode),
                                    Some(completion),
                                );
                                // The stream task records prefill's outcome.
                                response.extensions_mut().insert(BreakerOutcomesRecorded);
                                return (response, Some(decode));
                            }
                            other => {
                                decode_early = Some(other);
                                break;
                            }
                        }
                    }
                }
            }
        }

        // Otherwise poll both until prefill resolves; decode normally resolves
        // later, but may resolve first if it rejects the request outright.
        while prefill_result.is_none() && !decode_early.as_ref().is_some_and(Self::is_failed_leg) {
            tokio::select! {
                biased;
                pr = &mut prefill_fut => {
                    prefill_result = Some(pr);
                }
                dr = &mut decode_leg, if decode_early.is_none() => {
                    decode_early = Some(dr);
                }
            }
        }
        if let Some(slot) = &slot {
            slot.release();
        }
        if prefill_result.is_none()
            && decode_early
                .as_ref()
                .is_some_and(Self::is_decode_server_error)
        {
            if let Ok(pr) = tokio::time::timeout(PREFILL_VERDICT_GRACE, &mut prefill_fut).await {
                prefill_result = Some(pr);
            }
        }
        let Some(prefill_result) = prefill_result else {
            // Prefill would wait for a decode handshake that never comes until
            // its 300s bootstrap timeout; dropping its future closes the
            // connection, so the prefill engine aborts the request.
            drop(prefill_fut);
            let Some(leg) = decode_early else {
                unreachable!("the loop above exits only once prefill or decode resolved");
            };
            return match leg {
                Ok((decode, _decode_guard, decode_result)) => {
                    let response = self
                        .respond_to_failed_decode(
                            decode_result,
                            None,
                            &context,
                            Arc::clone(&prefill),
                            Arc::clone(&decode),
                        )
                        .await;
                    (response, Some(decode))
                }
                Err(mut response) => {
                    // Decode was never sent (no worker, dispatch timeout); the
                    // cancelled prefill is not at fault.
                    response.extensions_mut().insert(BreakerOutcomesRecorded);
                    (response, None)
                }
            };
        };

        // Decode can't generate without prefill's KV, so any prefill failure
        // (non-2xx / transport error) dooms the paired decode request, which would
        // otherwise block in WaitingForInput until the 300s disaggregation
        // timeout. Drop the decode future to close its connection; the decode
        // engine then detects the disconnect and aborts the request in ~4-8s.
        let prefill_failed = match &prefill_result {
            Ok(resp) => !resp.status().is_success(),
            Err(_) => true,
        };

        if prefill_failed {
            warn!(
                ci_event = "paired_decode_cancelled",
                role = "prefill",
                "Prefill failed; paired decode cancelled"
            );

            // Tick prefill by its real status (4xx = client fault). Don't record
            // decode: it was cancelled due to a prefill fault, not its own, so a
            // prefill error storm can't trip healthy decode breakers.
            let prefill_ok = match &prefill_result {
                Ok(r) => r.status().is_client_error(),
                Err(_) => false,
            };
            prefill.record_outcome(prefill_ok);

            // Status-faithful error shaping (4xx forwarded, transport/5xx -> 502).
            let mut response = match self
                .process_prefill_response(prefill_result, prefill.url(), false)
                .await
            {
                Err(error_response) => error_response,
                Ok(_) => error::bad_gateway(
                    "prefill_server_error",
                    "Prefill reported failure but returned a success response".to_string(),
                ),
            };
            response.extensions_mut().insert(BreakerOutcomesRecorded);
            return (response, None);
        }

        // Prefill ok: take decode's result, awaiting it if still pending.
        let leg = match decode_early {
            Some(leg) => leg,
            None => (&mut decode_leg).await,
        };
        let (decode, _decode_guard, decode_result) = match leg {
            Ok(leg) => leg,
            Err(response) => return (response, None),
        };

        events::RequestReceivedEvent {}.emit();

        let response = self
            .process_pd_responses(
                &context,
                Arc::clone(&prefill),
                Arc::clone(&decode),
                prefill_result,
                decode_result,
            )
            .await;
        (response, Some(decode))
    }

    async fn process_pd_responses(
        &self,
        context: &PDRequestContext<'_>,
        prefill: Arc<dyn Worker>,
        decode: Arc<dyn Worker>,
        prefill_result: Result<reqwest::Response, reqwest::Error>,
        decode_result: Result<reqwest::Response, reqwest::Error>,
    ) -> Response {
        if Self::is_failed_send(&decode_result) {
            return self
                .respond_to_failed_decode(
                    decode_result,
                    Some(&prefill_result),
                    context,
                    prefill,
                    decode,
                )
                .await;
        }

        // Process decode response
        match decode_result {
            Ok(res) => {
                let status = StatusCode::from_u16(res.status().as_u16())
                    .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                debug!("Decode response status: {}", status);

                // Process prefill response
                let prefill_body = if context.return_logprob {
                    match self
                        .process_prefill_response(
                            prefill_result,
                            prefill.url(),
                            context.return_logprob,
                        )
                        .await
                    {
                        Ok((_, body)) => body,
                        Err(error_response) => return error_response,
                    }
                } else {
                    // Even if we don't need logprobs, we should check prefill status
                    match self
                        .process_prefill_response(prefill_result, prefill.url(), false)
                        .await
                    {
                        Ok((_, body)) => body,
                        Err(error_response) => return error_response,
                    }
                };

                if context.is_stream {
                    // Streaming response
                    let prefill_logprobs = if context.return_logprob {
                        prefill_body
                            .as_ref()
                            .and_then(|body| serde_json::from_slice::<Value>(body).ok())
                            .and_then(|json| {
                                json.pointer("/meta_info/input_token_logprobs").cloned()
                            })
                    } else {
                        None
                    };

                    let response_headers = header_utils::preserve_response_headers(res.headers());

                    self.create_streaming_response(
                        res.bytes_stream(),
                        status,
                        prefill_logprobs,
                        context.return_logprob,
                        Some(response_headers),
                        prefill,
                        decode,
                        None,
                    )
                } else {
                    // Non-streaming response
                    if context.return_logprob {
                        self.process_non_streaming_response(
                            res,
                            status,
                            context.return_logprob,
                            prefill_body,
                        )
                        .await
                    } else {
                        // Direct passthrough when no logprobs needed
                        let response_headers =
                            header_utils::preserve_response_headers(res.headers());

                        match res.bytes().await {
                            Ok(decode_body) => {
                                let mut response = Response::new(Body::from(decode_body));
                                *response.status_mut() = status;
                                *response.headers_mut() = response_headers;
                                response
                            }
                            Err(_) => {
                                error!(
                                    ci_event = "worker_response_read_failed",
                                    role = "decode",
                                    "Worker response read failed"
                                );
                                error::internal_error(
                                    "read_response_failed",
                                    "Failed to read response",
                                )
                            }
                        }
                    }
                }
            }
            Err(_) => unreachable!("transport failures returned above"),
        }
    }

    fn is_failed_send(result: &Result<reqwest::Response, reqwest::Error>) -> bool {
        !matches!(result, Ok(res) if res.status().is_success())
    }

    /// A decode leg that was never sent or whose send failed.
    fn is_failed_leg(leg: &DecodeLeg) -> bool {
        match leg {
            Ok((_, _, result)) => Self::is_failed_send(result),
            Err(_) => true,
        }
    }

    /// A decode that answered with a 5xx, which may be fallout from its prefill.
    fn is_decode_server_error(leg: &DecodeLeg) -> bool {
        matches!(leg, Ok((_, _, Ok(res))) if res.status().is_server_error())
    }

    /// Shapes decode's non-2xx or transport failure into the client response
    /// and records both workers' breaker outcomes. `prefill_result` is `None`
    /// when decode failed first and prefill was cancelled; prefill is then not
    /// ticked, since the cancellation is not its fault.
    async fn respond_to_failed_decode(
        &self,
        decode_result: Result<reqwest::Response, reqwest::Error>,
        prefill_result: Option<&Result<reqwest::Response, reqwest::Error>>,
        context: &PDRequestContext<'_>,
        prefill: Arc<dyn Worker>,
        decode: Arc<dyn Worker>,
    ) -> Response {
        // A 4xx is a client fault, not a worker fault, for either worker.
        if let Some(prefill_result) = prefill_result {
            prefill.record_outcome(match prefill_result {
                Ok(res) => res.status().is_success() || res.status().is_client_error(),
                Err(_) => false,
            });
        }
        let mut response = match decode_result {
            Ok(res) => {
                let status = res.status();
                error!(
                    ci_event = "worker_http_error",
                    role = "decode",
                    status = status.as_u16(),
                    "Worker returned an error status"
                );
                // Streaming errors are ticked on drop by the `BreakerTrackedStream`
                // that `handle_decode_error_response` wraps them in.
                if !context.is_stream {
                    decode.record_outcome(status.is_client_error());
                }
                self.handle_decode_error_response(res, context, prefill, decode)
                    .await
            }
            Err(e) => {
                error!(
                    ci_event = "worker_request_failed",
                    role = "decode",
                    "Decode request failed"
                );
                decode.record_outcome(false);
                error::bad_gateway("decode_server_error", format!("Decode server error: {}", e))
            }
        };
        // The outer dispatcher must not record a status-derived outcome again.
        response.extensions_mut().insert(BreakerOutcomesRecorded);
        response
    }

    fn policies_need_request_text(&self) -> bool {
        let prefill_policy = self.policy_registry.get_prefill_policy();
        let decode_policy = self.policy_registry.get_decode_policy();
        prefill_policy.needs_request_text() || decode_policy.needs_request_text()
    }

    /// Builds the text used for cache-aware routing of a chat request.
    ///
    /// This must reflect the *full* conversation (system prompt, prior turns,
    /// the current message and tool context) so that KV-cache prefix matching
    /// routes to the worker that actually shares the most prefix. Using only the
    /// first message ignores the conversation history that drives KV reuse in
    /// multi-turn chats. See https://github.com/sgl-project/sglang/issues/26263.
    ///
    /// Returns `None` when the conversation has no text to route on, preserving
    /// the prior behavior of not feeding an empty key into prefix matching.
    fn build_chat_request_text(body: &ChatCompletionRequest) -> Option<String> {
        // `extract_text_for_routing` walks every message (system, prior turns,
        // current message, tool content) and is the same routing text the regular
        // (non-PD) router uses, keeping cache-aware routing consistent across both.
        let text = body.extract_text_for_routing();
        if text.is_empty() {
            None
        } else {
            Some(text)
        }
    }

    async fn select_pd_pair(
        &self,
        request_text: Option<&str>,
        model_id: Option<&str>,
        headers: Option<&HeaderMap>,
    ) -> Result<(Arc<dyn Worker>, Arc<dyn Worker>), String> {
        self.select_pd_pair_excluding(request_text, model_id, headers, &[])
            .await
    }

    async fn select_pd_pair_excluding(
        &self,
        request_text: Option<&str>,
        model_id: Option<&str>,
        headers: Option<&HeaderMap>,
        refused_prefills: &[String],
    ) -> Result<(Arc<dyn Worker>, Arc<dyn Worker>), String> {
        let prefill = self
            .select_worker(request_text, model_id, headers, false, None, refused_prefills)
            .await?;
        let decode = self
            .select_worker(request_text, model_id, headers, true, Some(&prefill), &[])
            .await?;
        Ok((prefill, decode))
    }

    async fn select_worker(
        &self,
        request_text: Option<&str>,
        model_id: Option<&str>,
        headers: Option<&HeaderMap>,
        decode: bool,
        paired_prefill: Option<&Arc<dyn Worker>>,
        refused_prefills: &[String],
    ) -> Result<Arc<dyn Worker>, String> {
        let effective_model_id = if !self.enable_igw { None } else { model_id };

        debug!(
            "Selecting PD worker: decode={}, enable_igw={}, model_id={:?}, effective_model_id={:?}",
            decode, self.enable_igw, model_id, effective_model_id
        );

        let workers = self.role_workers(effective_model_id, decode);
        // Discovered prefill/decode pairs (PD_PAIR_LABEL) never cross: a paired
        // prefill is eligible only while its own decode is available, and the
        // decode of a request is the selected prefill's peer.
        let workers = if decode {
            match paired_prefill {
                Some(prefill) => pair_decode_candidates(workers, prefill.as_ref()),
                None => workers,
            }
        } else {
            without_refused(
                pair_prefill_candidates(workers, &self.role_workers(effective_model_id, true)),
                refused_prefills,
            )
        };

        let (policy, role, label) = if decode {
            (
                self.policy_registry.get_decode_policy(),
                "decode",
                metrics_labels::WORKER_DECODE,
            )
        } else {
            (
                self.policy_registry.get_prefill_policy(),
                "prefill",
                metrics_labels::WORKER_PREFILL,
            )
        };

        // Get cached hash ring for consistent hashing
        let hash_ring = self
            .worker_registry
            .get_hash_ring(effective_model_id.unwrap_or(UNKNOWN_MODEL_ID));

        let worker = Self::pick_worker_by_policy_arc(
            &workers,
            &*policy,
            request_text,
            headers,
            hash_ring,
            role,
        )
        .await?;

        // Record worker selection metrics (Layer 3)
        Metrics::record_worker_selection(
            label,
            metrics_labels::CONNECTION_HTTP,
            model_id.unwrap_or(UNKNOWN_MODEL_ID),
            policy.name(),
        );

        Ok(worker)
    }

    /// Whether an eligible, available prefill has not refused this request yet:
    /// only then is a prefill's 429 worth another attempt.
    fn has_unrefused_prefill(&self, effective_model_id: Option<&str>, refused: &[String]) -> bool {
        let prefills = pair_prefill_candidates(
            self.role_workers(effective_model_id, false),
            &self.role_workers(effective_model_id, true),
        );
        !unrefused(&prefills, refused).is_empty()
    }

    fn role_workers(&self, effective_model_id: Option<&str>, decode: bool) -> Vec<Arc<dyn Worker>> {
        match effective_model_id {
            Some(model) => self
                .worker_registry
                .get_by_model(model)
                .iter()
                .filter(|w| match w.worker_type() {
                    WorkerType::Decode => decode,
                    WorkerType::Prefill { .. } => !decode,
                    _ => false,
                })
                .cloned()
                .collect(),
            None if decode => self.worker_registry.get_decode_workers(),
            None => self.worker_registry.get_prefill_workers(),
        }
    }

    async fn pick_worker_by_policy_arc(
        workers: &[Arc<dyn Worker>],
        policy: &dyn LoadBalancingPolicy,
        request_text: Option<&str>,
        headers: Option<&HeaderMap>,
        hash_ring: Option<Arc<HashRing>>,
        worker_type: &str,
    ) -> Result<Arc<dyn Worker>, String> {
        if workers.is_empty() {
            return Err(format!(
                "No {} workers available. Please check if {} servers are configured and healthy.",
                worker_type, worker_type
            ));
        }

        let available_workers: Vec<Arc<dyn Worker>> = workers
            .iter()
            .filter(|w| w.is_available())
            .cloned()
            .collect();

        if available_workers.is_empty() {
            return Err(format!(
                "No available {} workers (all circuits open or unhealthy)",
                worker_type
            ));
        }

        let selected_idx = policy
            .select_worker(
                &available_workers,
                &SelectWorkerInfo {
                    request_text,
                    tokens: None, // HTTP doesn't have tokens, use gRPC for PrefixHash
                    headers,
                    hash_ring,
                },
            )
            .await
            .ok_or_else(|| {
                format!(
                    "Policy {} failed to select a {} worker",
                    policy.name(),
                    worker_type
                )
            })?;

        Ok(available_workers[selected_idx].clone())
    }

    #[allow(clippy::too_many_arguments)]
    fn create_streaming_response(
        &self,
        stream: impl futures_util::Stream<Item = Result<bytes::Bytes, reqwest::Error>> + Send + 'static,
        status: StatusCode,
        prefill_logprobs: Option<Value>,
        return_logprob: bool,
        headers: Option<HeaderMap>,
        prefill: Arc<dyn Worker>,
        decode: Arc<dyn Worker>,
        prefill_completion: Option<PrefillCompletion>,
    ) -> Response {
        use crate::core::AttachedBody;

        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();

        // Uses select! to race stream.next() against tx.closed() so that
        // when the client disconnects the upstream HTTP connection is dropped
        // promptly, allowing the engine to abort the request.
        // `biased;` drains a ready upstream chunk before observing client
        // disconnect, so a chunk already produced by reqwest reaches the
        // client (and the logprob merger) before we tear the loop down.
        //
        // The upstream stream is wrapped in `BreakerTrackedStream` so the
        // decode worker's circuit breaker is updated once on drop: success
        // on clean completion (`[DONE]` sentinel or `None`), failure on
        // stream error, neither on client disconnect. PD's pre-PR semantics
        // treated 4xx (client error) as not-a-worker-fault, so we only
        // pre-mark the wrapper as Errored on 5xx — `handle_decode_error_response`
        // synthesizes a single-chunk SSE error envelope that would otherwise
        // stream cleanly to None and record a spurious success.
        let mut tracked =
            BreakerTrackedStream::new(stream, Arc::clone(&decode), decode.url().to_string());
        if !(status.is_success() || status.is_client_error()) {
            tracked.mark_errored();
        }
        let prefill_for_outcome = prefill.clone();
        // Set only when decode is relayed before prefill finished; `pending()`
        // keeps the select arm below inert otherwise.
        let mut prefill_pending = prefill_completion.is_some();
        let mut prefill_wait: PrefillCompletion = prefill_completion
            .unwrap_or_else(|| -> PrefillCompletion { Box::pin(std::future::pending()) });
        tokio::spawn(async move {
            let mut client_gone = false;
            loop {
                tokio::select! {
                    biased;
                    outcome = &mut prefill_wait, if prefill_pending => {
                        prefill_pending = false;
                        if let Err(failure) = outcome {
                            prefill_for_outcome.record_outcome(failure.worker_ok);
                            // Decode can't finish without prefill; dropping its
                            // stream below closes the connection and aborts it.
                            let payload = json!({
                                "message": failure.message,
                                "status": failure.status.as_u16(),
                            });
                            let sse_data = format!("data: {}\n\n", json!({ "error": payload }));
                            let _ = tx.send(Ok(bytes::Bytes::from(sse_data)));
                            break;
                        }
                        prefill_for_outcome.record_outcome(true);
                    }
                    chunk_result = tracked.next() => {
                        match chunk_result {
                            Some(Ok(chunk)) => {
                                let is_done = memmem::find(&chunk, b"data: [DONE]").is_some();

                                let result = if return_logprob && prefill_logprobs.is_some() {
                                    Self::merge_streaming_logprobs(prefill_logprobs.clone(), &chunk)
                                        .unwrap_or(chunk)
                                } else {
                                    chunk
                                };

                                // Mark the wrapper completed before the client
                                // send: upstream finished cleanly regardless of
                                // whether the client is still listening, and
                                // the worker deserves the success tick either
                                // way. `mark_completed` is a no-op once Errored
                                // is set, so the synthetic-error path is unaffected.
                                if is_done {
                                    tracked.mark_completed();
                                }

                                if tx.send(Ok(result)).is_err() {
                                    tracing::debug!(
                                        "Receiver dropped (likely client disconnect), \
                                        cancelling upstream PD stream"
                                    );
                                    client_gone = true;
                                    break;
                                }

                                if is_done {
                                    break;
                                }
                            }
                            Some(Err(e)) => {
                                // BreakerTrackedStream already logged the error
                                // and marked the terminal state as Errored so
                                // the worker's circuit breaker will tick on drop.
                                let _ = tx.send(Err(format!("Stream error: {}", e)));
                                break;
                            }
                            None => break,
                        }
                    }
                    _ = tx.closed() => {
                        tracing::info!(
                            ci_event = "client_disconnected", role = "decode",
                            "Client disconnected; upstream PD stream cancelled"
                        );
                        client_gone = true;
                        break;
                    }
                }
            }
            // Decode ended first: let prefill's response finish (it's bounded by
            // the stream deadline) so its connection closes cleanly and its
            // outcome is recorded. A client disconnect drops it instead, which
            // cancels prefill along with decode.
            if prefill_pending && !client_gone {
                let worker_ok = match prefill_wait.await {
                    Ok(()) => true,
                    Err(failure) => failure.worker_ok,
                };
                prefill_for_outcome.record_outcome(worker_ok);
            }
        });

        let stream = UnboundedReceiverStream::new(rx);
        let body = Body::from_stream(stream);

        let guards = vec![
            WorkerLoadGuard::new(prefill, headers.as_ref()),
            WorkerLoadGuard::new(decode, headers.as_ref()),
        ];

        let mut response = Response::new(body);
        *response.status_mut() = status;

        let mut response_headers = headers.unwrap_or_default();
        response_headers.insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
        *response.headers_mut() = response_headers;

        AttachedBody::wrap_response(response, guards)
    }

    /// Prefill's completion for an early-relayed decode stream: wait for its
    /// headers unless they already arrived, then drain its body.
    fn prefill_completion(
        resolved: Option<Result<reqwest::Response, reqwest::Error>>,
        pending: Pin<
            Box<impl Future<Output = Result<reqwest::Response, reqwest::Error>> + Send + 'static>,
        >,
        _prefill_url: String,
    ) -> PrefillCompletion {
        Box::pin(async move {
            let result = match resolved {
                Some(result) => result,
                None => pending.await,
            };
            let response = result.map_err(|e| {
                error!(
                    ci_event = "worker_request_failed",
                    role = "prefill",
                    "Prefill request failed after decode started streaming"
                );
                PrefillStreamFailure {
                    status: StatusCode::BAD_GATEWAY,
                    message: format!("Prefill server error: {}", e),
                    worker_ok: false,
                }
            })?;
            let status = StatusCode::from_u16(response.status().as_u16())
                .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            if !status.is_success() {
                let body = response
                    .text()
                    .await
                    .unwrap_or_else(|_| "Unknown prefill error".to_string());
                error!(
                    ci_event = "worker_http_error",
                    role = "prefill",
                    status = status.as_u16(),
                    "Worker returned an error status"
                );
                return Err(PrefillStreamFailure {
                    status,
                    message: format!("Prefill server error ({}): {}", status, body),
                    worker_ok: status.is_client_error(),
                });
            }
            response.bytes().await.map(|_| ()).map_err(|e| {
                warn!(
                    ci_event = "worker_response_read_failed",
                    role = "prefill",
                    "Worker response read failed"
                );
                PrefillStreamFailure {
                    status: StatusCode::BAD_GATEWAY,
                    message: format!("Prefill response failed: {}", e),
                    worker_ok: false,
                }
            })
        })
    }

    // Helper to process non-streaming decode response with logprob merging
    async fn process_non_streaming_response(
        &self,
        res: reqwest::Response,
        status: StatusCode,
        return_logprob: bool,
        prefill_body: Option<bytes::Bytes>,
    ) -> Response {
        let response = res.bytes().await;
        let decode_body = match response {
            Ok(decode_body) => decode_body,
            Err(_) => {
                error!(
                    ci_event = "worker_response_read_failed",
                    role = "decode",
                    "Worker response read failed"
                );
                return error::internal_error("read_response_failed", "Failed to read response");
            }
        };

        if !return_logprob {
            return (status, decode_body).into_response();
        }

        let Some(prefill_body) = prefill_body else {
            return (status, decode_body).into_response();
        };

        // Merge logprobs from prefill and decode
        let (Ok(prefill_json), Ok(mut decode_json)) = (
            serde_json::from_slice::<Value>(&prefill_body),
            serde_json::from_slice::<Value>(&decode_body),
        ) else {
            warn!("Failed to parse responses for logprob merging");
            return (status, decode_body).into_response();
        };

        Self::merge_logprobs_in_json(&prefill_json, &mut decode_json);

        // Return merged response
        match serde_json::to_vec(&decode_json) {
            Ok(body) => (status, body).into_response(),
            Err(_) => {
                error!(
                    ci_event = "response_serialization_failed",
                    "Response serialization failed"
                );
                (status, decode_body).into_response()
            }
        }
    }

    // Helper to process prefill response and extract body if needed for logprobs
    async fn process_prefill_response(
        &self,
        prefill_result: Result<reqwest::Response, reqwest::Error>,
        prefill_url: &str,
        return_logprob: bool,
    ) -> Result<(StatusCode, Option<bytes::Bytes>), Response> {
        // Check prefill result first - it's critical for disaggregated mode
        let prefill_response = match prefill_result {
            Ok(response) => response,
            Err(e) => {
                error!(
                    ci_event = "worker_request_failed",
                    role = "prefill",
                    "Prefill request failed"
                );

                // Return error immediately - don't wait for decode to timeout
                return Err(error::bad_gateway(
                    "prefill_server_error",
                    format!(
                        "Prefill server error: {}. This will cause decode timeout.",
                        e
                    ),
                ));
            }
        };

        let prefill_status = StatusCode::from_u16(prefill_response.status().as_u16())
            .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);

        // Check if prefill succeeded
        if !prefill_status.is_success() {
            // Get error body from prefill
            let error_msg = prefill_response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown prefill error".to_string());

            error!(
                ci_event = "worker_http_error",
                role = "prefill",
                status = prefill_status.as_u16(),
                "Worker returned an error status"
            );

            // Map prefill_status to appropriate error function
            let error_response = match prefill_status {
                StatusCode::BAD_REQUEST => error::bad_request(
                    "prefill_bad_request",
                    format!("Prefill server error ({}): {}", prefill_status, error_msg),
                ),
                StatusCode::NOT_FOUND => error::not_found(
                    "prefill_not_found",
                    format!("Prefill server error ({}): {}", prefill_status, error_msg),
                ),
                StatusCode::INTERNAL_SERVER_ERROR => error::internal_error(
                    "prefill_internal_error",
                    format!("Prefill server error ({}): {}", prefill_status, error_msg),
                ),
                // The prefill engine sheds load (its start deadline or queue
                // limit): keep the 429 and tell the client when to retry,
                // instead of reporting our own overload as a 500.
                StatusCode::TOO_MANY_REQUESTS => {
                    let mut busy = error::too_many_requests(
                        "prefill_busy",
                        format!("Prefill server busy ({}): {}", prefill_status, error_msg),
                        PREFILL_BUSY_RETRY_AFTER_SECONDS,
                    );
                    busy.extensions_mut()
                        .insert(PrefillRefused(prefill_url.to_string()));
                    busy
                }
                StatusCode::SERVICE_UNAVAILABLE => error::service_unavailable(
                    "prefill_unavailable",
                    format!("Prefill server error ({}): {}", prefill_status, error_msg),
                ),
                StatusCode::BAD_GATEWAY => error::bad_gateway(
                    "prefill_bad_gateway",
                    format!("Prefill server error ({}): {}", prefill_status, error_msg),
                ),
                _ => error::internal_error(
                    "prefill_error",
                    format!("Prefill server error ({}): {}", prefill_status, error_msg),
                ),
            };
            return Err(error_response);
        }

        // Read prefill body if needed for logprob merging
        let prefill_body = if return_logprob {
            match prefill_response.bytes().await {
                Ok(body) => Some(body),
                Err(_) => {
                    warn!(
                        ci_event = "worker_response_read_failed",
                        role = "prefill",
                        "Worker response read failed"
                    );
                    None
                }
            }
        } else {
            // For non-logprob requests, just consume the response without storing
            debug!("Consuming prefill response body (non-logprob request)");
            match prefill_response.bytes().await {
                Ok(_) => debug!("Prefill response consumed successfully"),
                Err(_) => warn!(
                    ci_event = "worker_response_read_failed",
                    role = "prefill",
                    "Worker response read failed"
                ),
            }
            None
        };

        Ok((prefill_status, prefill_body))
    }

    fn build_post_with_headers(
        &self,
        client: &Client,
        endpoint_url: &str,
        json_request: &Value,
        headers: Option<&HeaderMap>,
        connection_close: bool,
    ) -> reqwest::RequestBuilder {
        let mut request = client.post(endpoint_url).json(json_request);
        if connection_close {
            request = request.header("Connection", "close");
        }
        if let Some(headers) = headers {
            for (name, value) in headers.iter() {
                if header_utils::should_forward_request_header(name.as_str()) {
                    if let Ok(val) = value.to_str() {
                        request = request.header(name, val);
                    }
                }
            }
        }
        request
    }

    // Helper to merge logprobs from prefill and decode responses
    // Optimized to avoid double cloning by taking ownership of decode array
    fn merge_logprobs_in_json(prefill_json: &Value, decode_json: &mut Value) -> bool {
        if let (Some(prefill_meta), Some(decode_meta)) = (
            prefill_json.get("meta_info"),
            decode_json.get_mut("meta_info"),
        ) {
            if let (Some(prefill_logprobs), Some(decode_logprobs)) = (
                prefill_meta.get("input_token_logprobs"),
                decode_meta.get_mut("input_token_logprobs"),
            ) {
                if let Some(prefill_arr) = prefill_logprobs.as_array() {
                    // Take ownership of decode array to avoid cloning it
                    let decode_arr = std::mem::take(decode_logprobs);
                    if let Value::Array(decode_vec) = decode_arr {
                        // Pre-allocate merged array with exact capacity
                        let mut merged = Vec::with_capacity(prefill_arr.len() + decode_vec.len());
                        merged.extend(prefill_arr.iter().cloned());
                        merged.extend(decode_vec);
                        decode_meta["input_token_logprobs"] = Value::Array(merged);
                        return true;
                    }
                }
            }
        }
        false
    }

    // Simple helper to merge logprobs in streaming responses
    // Optimized to reduce allocations in the merge path
    fn merge_streaming_logprobs(
        prefill_logprobs: Option<Value>,
        decode_chunk: &[u8],
    ) -> Result<bytes::Bytes, ()> {
        // Skip non-data chunks
        let chunk_str = std::str::from_utf8(decode_chunk).map_err(|_| ())?;
        if !chunk_str.starts_with("data: ") || chunk_str.contains("[DONE]") {
            return Err(());
        }

        // Parse JSON from chunk
        let json_str = chunk_str.trim_start_matches("data: ").trim();
        let mut decode_json: Value = serde_json::from_str(json_str).map_err(|_| ())?;

        // Merge prefill logprobs if available
        if let Some(ref p_logprobs) = prefill_logprobs {
            if let Some(meta) = decode_json.get_mut("meta_info") {
                if let Some(d_logprobs) = meta.get_mut("input_token_logprobs") {
                    if let Some(p_arr) = p_logprobs.as_array() {
                        // Take ownership of decode array to avoid cloning it
                        let decode_arr = std::mem::take(d_logprobs);
                        if let Value::Array(d_vec) = decode_arr {
                            // Pre-allocate merged array with exact capacity
                            let mut merged = Vec::with_capacity(p_arr.len() + d_vec.len());
                            merged.extend(p_arr.iter().cloned());
                            merged.extend(d_vec);
                            *d_logprobs = Value::Array(merged);
                        }
                    }
                }
            }
        }

        // Re-serialize
        let merged_str = format!(
            "data: {}\n\n",
            serde_json::to_string(&decode_json).unwrap_or_default()
        );
        Ok(bytes::Bytes::from(merged_str))
    }
}

#[async_trait]
impl RouterTrait for PDRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn health_generate(&self, _req: Request<Body>) -> Response {
        // Note: This endpoint actually causes the model to generate tokens, so we only test one pair

        // Select a random worker pair using the policy
        let (prefill, decode) = match self.select_pd_pair(None, None, None).await {
            Ok(pair) => pair,
            Err(e) => {
                return error::service_unavailable(
                    "no_healthy_worker_pair",
                    format!("No healthy worker pair available: {}", e),
                );
            }
        };

        let prefill_url = Self::worker_endpoint_url(prefill.as_ref(), "health_generate");
        let decode_url = Self::worker_endpoint_url(decode.as_ref(), "health_generate");
        let (prefill_result, decode_result) = tokio::join!(
            self.client.get(&prefill_url).send(),
            self.client.get(&decode_url).send()
        );

        // Check results
        let mut errors = Vec::new();

        match prefill_result {
            Ok(res) if res.status().is_success() => {
                debug!(
                    "Health generate passed for prefill server: {}",
                    prefill.url()
                );
            }
            Ok(res) => {
                errors.push(format!(
                    "Prefill {} returned status {}",
                    prefill.url(),
                    res.status()
                ));
            }
            Err(e) => {
                errors.push(format!("Prefill {} error: {}", prefill.url(), e));
            }
        }

        match decode_result {
            Ok(res) if res.status().is_success() => {
                debug!("Health generate passed for decode server: {}", decode.url());
            }
            Ok(res) => {
                errors.push(format!(
                    "Decode {} returned status {}",
                    decode.url(),
                    res.status()
                ));
            }
            Err(e) => {
                errors.push(format!("Decode {} error: {}", decode.url(), e));
            }
        }

        if errors.is_empty() {
            (
                StatusCode::OK,
                format!(
                    "Health generate passed on selected pair: prefill={}, decode={}",
                    prefill.url(),
                    decode.url()
                ),
            )
                .into_response()
        } else {
            error::service_unavailable(
                "health_generate_failed",
                format!("Health generate failed: {:?}", errors),
            )
        }
    }

    async fn get_server_info(&self, _req: Request<Body>) -> Response {
        // Get info from the first decode server to match sglang's server info format
        // Note: We use decode workers for server info to match expected format
        self.proxy_to_first_prefill_worker("server_info", None)
            .await
    }

    async fn get_models(&self, req: Request<Body>) -> Response {
        // Extract headers first to avoid Send issues
        let headers = header_utils::copy_request_headers(&req);

        // Proxy to first prefill worker
        self.proxy_to_first_prefill_worker("v1/models", Some(headers))
            .await
    }

    async fn get_model_info(&self, req: Request<Body>) -> Response {
        // Extract headers first to avoid Send issues
        let headers = header_utils::copy_request_headers(&req);

        // Proxy to first prefill worker
        self.proxy_to_first_prefill_worker("model_info", Some(headers))
            .await
    }

    async fn route_generate(
        &self,
        headers: Option<&HeaderMap>,
        body: &GenerateRequest,
        model_id: Option<&str>,
    ) -> Response {
        let is_stream = body.stream;
        let return_logprob = body.return_logprob.unwrap_or(false);

        let request_text = if self.policies_need_request_text() {
            body.text.as_deref().map(|s| s.to_string())
        } else {
            None
        };

        let batch_size = Self::get_generate_batch_size(body);

        let context = PDRequestContext {
            route: "/generate",
            batch_size,
            is_stream,
            return_logprob,
            request_text,
            model_id,
            headers: headers.cloned(),
            input_ids: None,
        };

        self.execute_dual_dispatch(headers, body, context).await
    }

    async fn route_chat(
        &self,
        headers: Option<&HeaderMap>,
        body: &ChatCompletionRequest,
        model_id: Option<&str>,
    ) -> Response {
        let is_stream = body.stream;
        let return_logprob = body.logprobs;

        let request_text = if self.policies_need_request_text() {
            Self::build_chat_request_text(body)
        } else {
            None
        };

        // Calculate batch size
        let batch_size = Self::get_chat_batch_size(body);
        let input_ids = match (&self.prompt_encoder, batch_size) {
            (Some(encoder), None) => Self::chat_input_ids(encoder, body).await,
            (Some(_), Some(_)) => {
                Metrics::record_input_ids_forwarding("batch");
                None
            }
            (None, _) => None,
        };

        let context = PDRequestContext {
            route: "/v1/chat/completions",
            batch_size,
            is_stream,
            return_logprob,
            request_text,
            model_id,
            headers: headers.cloned(),
            input_ids,
        };

        self.execute_dual_dispatch(headers, body, context).await
    }

    async fn route_completion(
        &self,
        headers: Option<&HeaderMap>,
        body: &CompletionRequest,
        model_id: Option<&str>,
    ) -> Response {
        let is_stream = body.stream;
        let return_logprob = body.logprobs.is_some();

        let request_text = if self.policies_need_request_text() {
            match &body.prompt {
                StringOrArray::String(s) => Some(s.clone()),
                StringOrArray::Array(v) => v.first().map(|s| s.to_string()),
            }
        } else {
            None
        };

        // Calculate batch size
        let batch_size = Self::get_completion_batch_size(body);

        let context = PDRequestContext {
            route: "/v1/completions",
            batch_size,
            is_stream,
            return_logprob,
            request_text,
            model_id,
            headers: headers.cloned(),
            input_ids: None,
        };

        self.execute_dual_dispatch(headers, body, context).await
    }

    async fn route_messages(
        &self,
        headers: Option<&HeaderMap>,
        body: &CreateMessageRequest,
        model_id: Option<&str>,
    ) -> Response {
        let request_text = if self.policies_need_request_text() {
            let text = body.extract_text_for_routing();
            (!text.is_empty()).then_some(text)
        } else {
            None
        };
        let context = PDRequestContext {
            route: "/v1/messages",
            batch_size: None,
            is_stream: body.is_stream(),
            return_logprob: false,
            request_text,
            model_id,
            headers: headers.cloned(),
            input_ids: None,
        };

        self.execute_dual_dispatch(headers, body, context).await
    }

    async fn route_responses(
        &self,
        headers: Option<&HeaderMap>,
        body: &ResponsesRequest,
        model_id: Option<&str>,
    ) -> Response {
        let is_stream = body.is_stream();

        // Reject detached requests even when workers lack response-store
        // admission checks: the PD router cannot complete their retrieval /
        // cancel lifecycle. Attached requests still undergo serving-side
        // capability validation, including rejection of background streams
        // when response storage is unavailable.
        if body.background.unwrap_or(false) && !is_stream {
            warn!("PD mode does not support detached background responses; returning bad request");
            return error::bad_request(
                "pd_unsupported_background_responses",
                "PD mode does not support background responses without streaming",
            );
        }

        let request_text = if self.policies_need_request_text() {
            let text = body.extract_text_for_routing();
            (!text.is_empty()).then_some(text)
        } else {
            None
        };

        let context = PDRequestContext {
            route: "/v1/responses",
            // The Responses API carries one logical response per request.
            batch_size: None,
            is_stream,
            // The PD logprob merging expects /generate-style meta_info,
            // which the Responses API schema does not carry.
            return_logprob: false,
            request_text,
            model_id,
            headers: headers.cloned(),
            input_ids: None,
        };

        self.execute_dual_dispatch(headers, body, context).await
    }

    async fn route_rerank(
        &self,
        headers: Option<&HeaderMap>,
        body: &RerankRequest,
        model_id: Option<&str>,
    ) -> Response {
        // Extract text for cache-aware routing
        let req_text = if self.policies_need_request_text() {
            Some(body.query.clone())
        } else {
            None
        };

        let context = PDRequestContext {
            route: "/v1/rerank",
            batch_size: None,
            is_stream: false,
            return_logprob: false,
            request_text: req_text,
            model_id,
            headers: headers.cloned(),
            input_ids: None,
        };

        self.execute_dual_dispatch(headers, body, context).await
    }

    async fn route_embeddings(
        &self,
        headers: Option<&HeaderMap>,
        body: &EmbeddingRequest,
        model_id: Option<&str>,
    ) -> Response {
        let _ = (headers, body, model_id);
        warn!("PD mode does not support /v1/embeddings; returning bad request");
        error::bad_request(
            "pd_unsupported_embeddings",
            "PD mode does not support /v1/embeddings",
        )
    }

    async fn route_classify(
        &self,
        headers: Option<&HeaderMap>,
        body: &ClassifyRequest,
        model_id: Option<&str>,
    ) -> Response {
        let _ = (headers, body, model_id);
        warn!("PD mode does not support /v1/classify; returning bad request");
        error::bad_request(
            "pd_unsupported_classify",
            "PD mode does not support /v1/classify",
        )
    }

    fn router_type(&self) -> &'static str {
        "pd"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{BasicWorkerBuilder, DPAwareWorkerBuilder, WorkerType};


    #[test]
    fn input_ids_skip_non_text_parts() {
        let ok = json!({"messages": [{"role": "user", "content": "hi"},
            {"role": "assistant", "content": "a", "reasoning_content": "r"},
            {"role": "user", "content": [{"type": "text", "text": "x"}]}]});
        assert!(!PDRouter::has_non_text_parts(&ok));
        let media = json!({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "x"}, {"type": "image_url", "image_url": {"url": "https://a/b.png"}}]}]});
        assert!(PDRouter::has_non_text_parts(&media));
    }

    #[test]
    fn typed_chat_request_drops_caller_ids_and_reasoning_alias() {
        // The router renders the typed request that the workers also receive,
        // so caller input_ids and an assistant `reasoning` alias reach neither.
        let body: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"},
                {"role": "assistant", "content": "a", "reasoning": "r"}],
            "input_ids": [1, 2]
        }))
        .unwrap();
        let value = serde_json::to_value(&body).unwrap();
        assert!(value.get("input_ids").is_none());
        assert!(value["messages"][1].get("reasoning").is_none());
    }

    #[test]
    fn test_sse_comment_only() {
        for held in [
            &b": keep-alive\n\n"[..],
            b":\r\n\r\n",
            b"",
            b"\n",
            b": a\n: b\n\n",
        ] {
            assert!(
                is_sse_comment_only(held),
                "{:?}",
                String::from_utf8_lossy(held)
            );
        }
        for data in [
            &b"data: {\"text\":\"x\"}\n\n"[..],
            b": keep-alive\n\ndata: x\n\n",
            b"event: error\n\n",
            b": keep-al",
            b"data: [DONE]\n\n",
            b"\rdata: x\n\n",
        ] {
            assert!(
                !is_sse_comment_only(data),
                "{:?}",
                String::from_utf8_lossy(data)
            );
        }
    }

    fn create_test_pd_router() -> PDRouter {
        let worker_registry = Arc::new(WorkerRegistry::new());
        let policy_registry =
            Arc::new(PolicyRegistry::new(crate::config::PolicyConfig::RoundRobin));

        PDRouter {
            worker_registry,
            policy_registry,
            client: Client::new(),
            retry_config: RetryConfig::default(),
            api_key: Some("test_api_key".to_string()),
            enable_igw: false,
            decode_gate: None,
            request_timeout: Duration::from_secs(600),
            prompt_encoder: None,
            prefill_busy_keep_affinity: false,
        }
    }

    fn create_test_worker(url: String, worker_type: WorkerType, healthy: bool) -> Box<dyn Worker> {
        let worker = BasicWorkerBuilder::new(url)
            .worker_type(worker_type)
            .build();
        worker.set_healthy(healthy);
        Box::new(worker)
    }

    #[test]
    fn test_chat_request_text_uses_full_conversation() {
        // Regression test for https://github.com/sgl-project/sglang/issues/26263
        // Cache-aware routing must build its text from the full conversation, not
        // just the first message, so that KV-cache prefix matching reflects what
        // the worker will actually process in a multi-turn chat.
        let body: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "First question about apples."},
                {"role": "assistant", "content": "Apples are red."},
                {"role": "user", "content": "Follow up question about oranges."}
            ]
        }))
        .expect("valid chat request");

        let text = PDRouter::build_chat_request_text(&body)
            .expect("multi-message chat should produce routing text");

        assert!(
            text.contains("apples"),
            "routing text must include earlier turns, got: {text:?}"
        );
        assert!(
            text.contains("oranges"),
            "routing text must include later turns (not only the first message), got: {text:?}"
        );
    }

    #[test]
    fn test_chat_request_text_none_when_no_text() {
        // When the conversation carries no text content, no routing text should
        // be produced (None) rather than an empty string, preserving the prior
        // PD behavior. See https://github.com/sgl-project/sglang/issues/26263.
        let body: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [
                {"role": "user", "content": ""}
            ]
        }))
        .expect("valid chat request");

        assert!(
            PDRouter::build_chat_request_text(&body).is_none(),
            "empty conversation text should produce None, not Some(\"\")"
        );
    }

    #[tokio::test]
    async fn test_select_healthy_prefill_worker() {
        let router = create_test_pd_router();

        let healthy_worker = create_test_worker(
            "http://healthy".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            true,
        );
        let unhealthy_worker = create_test_worker(
            "http://unhealthy".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            false,
        );
        let decode_worker =
            create_test_worker("http://decode".to_string(), WorkerType::Decode, true);

        router.worker_registry.register(Arc::from(unhealthy_worker));
        router.worker_registry.register(Arc::from(healthy_worker));
        router.worker_registry.register(Arc::from(decode_worker));

        let result = router.select_pd_pair(None, None, None).await;

        assert!(result.is_ok());
        let (prefill, _decode) = result.unwrap();

        assert_eq!(prefill.url(), "http://healthy");
        assert!(prefill.is_healthy());
    }

    #[test]
    fn test_without_refused_skips_refused_prefills_while_others_are_available() {
        let prefill = |url: &str, healthy| -> Arc<dyn Worker> {
            Arc::from(create_test_worker(
                url.to_string(),
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
                healthy,
            ))
        };
        let urls = |workers: Vec<Arc<dyn Worker>>| -> Vec<String> {
            workers.iter().map(|w| w.url().to_string()).collect()
        };
        let a = prefill("http://a", true);
        let b = prefill("http://b", true);
        let down = prefill("http://down", false);

        let all = vec![a.clone(), b.clone(), down.clone()];
        assert_eq!(urls(without_refused(all.clone(), &[])).len(), 3);
        assert_eq!(urls(without_refused(all, &["http://a".into()])), ["http://b"]);
        // Nothing available is left: keep every candidate, so selection reports
        // the pool as it is.
        let tried = vec![a.clone(), down.clone()];
        assert_eq!(urls(without_refused(tried, &["http://a".into()])).len(), 2);
    }

    #[tokio::test]
    async fn test_a_prefill_429_is_retried_only_while_an_available_prefill_has_not_refused() {
        let router = create_test_pd_router();
        for (url, healthy) in [("http://a", true), ("http://b", true), ("http://down", false)] {
            router.worker_registry.register(Arc::from(create_test_worker(
                url.to_string(),
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
                healthy,
            )));
        }
        router.worker_registry.register(Arc::from(create_test_worker(
            "http://decode".to_string(),
            WorkerType::Decode,
            true,
        )));

        assert!(router.has_unrefused_prefill(None, &["http://a".into()]));
        // The only prefill not tried yet is unavailable: return the 429.
        assert!(!router.has_unrefused_prefill(None, &["http://a".into(), "http://b".into()]));
    }

    #[tokio::test]
    async fn test_empty_worker_lists() {
        let router = create_test_pd_router();

        let result = router.select_pd_pair(None, None, None).await;

        assert!(result.is_err());
        assert!(result.unwrap_err().contains("No prefill workers available"));
    }

    #[test]
    fn test_worker_endpoint_url_uses_base_url_for_dp_aware_worker() {
        let worker = DPAwareWorkerBuilder::new("http://prefill:30000", 2, 4)
            .worker_type(WorkerType::Prefill {
                bootstrap_port: Some(8998),
            })
            .build();

        assert_eq!(
            PDRouter::worker_endpoint_url(&worker, "health_generate"),
            "http://prefill:30000/health_generate"
        );
        assert_eq!(
            PDRouter::worker_endpoint_url(&worker, "/v1/models"),
            "http://prefill:30000/v1/models"
        );
    }

    #[tokio::test]
    async fn test_prepare_pd_worker_requests_uses_dp_aware_rank() {
        let prefill = DPAwareWorkerBuilder::new("http://prefill:30000", 2, 4)
            .worker_type(WorkerType::Prefill {
                bootstrap_port: Some(8998),
            })
            .build();
        let decode = DPAwareWorkerBuilder::new("http://decode:30001", 1, 4)
            .worker_type(WorkerType::Decode)
            .build();
        let request = json!({
            "prompt": "shared prefix",
            "max_tokens": 8,
            "bootstrap_host": "prefill",
            "bootstrap_port": 8998,
            "bootstrap_room": 1234,
        });

        let (prefill_request, decode_request) =
            PDRouter::prepare_pd_worker_requests("/v1/completions", &request, &prefill, &decode)
                .await
                .unwrap();

        assert_eq!(
            prefill_request.endpoint_url,
            "http://prefill:30000/v1/completions"
        );
        assert_eq!(prefill_request.body["data_parallel_rank"], 2);
        assert!(prefill_request.body.get("disagg_prefill_dp_rank").is_none());

        assert_eq!(
            decode_request.endpoint_url,
            "http://decode:30001/v1/completions"
        );
        assert_eq!(decode_request.body["data_parallel_rank"], 1);
        assert_eq!(decode_request.body["disagg_prefill_dp_rank"], 2);
        assert_eq!(decode_request.body["bootstrap_room"], 1234);
        assert!(matches!(prefill_request.body, Cow::Owned(_)));
        assert!(matches!(decode_request.body, Cow::Owned(_)));
    }

    #[tokio::test]
    async fn test_prepare_pd_worker_requests_preserves_non_dp_workers() {
        let prefill = BasicWorkerBuilder::new("http://prefill:30000")
            .worker_type(WorkerType::Prefill {
                bootstrap_port: Some(8998),
            })
            .build();
        let decode = BasicWorkerBuilder::new("http://decode:30001")
            .worker_type(WorkerType::Decode)
            .build();
        let request = json!({
            "prompt": "shared prefix",
            "max_tokens": 8,
            "bootstrap_room": 1234,
        });

        let (prefill_request, decode_request) =
            PDRouter::prepare_pd_worker_requests("/v1/completions", &request, &prefill, &decode)
                .await
                .unwrap();

        assert_eq!(
            prefill_request.endpoint_url,
            "http://prefill:30000/v1/completions"
        );
        assert_eq!(
            decode_request.endpoint_url,
            "http://decode:30001/v1/completions"
        );
        assert!(prefill_request.body.get("data_parallel_rank").is_none());
        assert!(decode_request.body.get("data_parallel_rank").is_none());
        assert!(decode_request.body.get("disagg_prefill_dp_rank").is_none());
        assert!(matches!(prefill_request.body, Cow::Borrowed(_)));
        assert!(matches!(decode_request.body, Cow::Borrowed(_)));
    }

    #[test]
    fn test_worker_load_metrics() {
        let prefill_worker: Arc<dyn Worker> = Arc::from(create_test_worker(
            "http://prefill".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            true,
        ));
        let decode_worker: Arc<dyn Worker> = Arc::from(create_test_worker(
            "http://decode".to_string(),
            WorkerType::Decode,
            true,
        ));

        let _prefill_guard = WorkerLoadGuard::new(prefill_worker.clone(), None);
        let _decode_guard = WorkerLoadGuard::new(decode_worker.clone(), None);

        assert_eq!(prefill_worker.load(), 1);
        assert_eq!(decode_worker.load(), 1);

        drop(_prefill_guard);
        drop(_decode_guard);

        assert_eq!(prefill_worker.load(), 0);
        assert_eq!(decode_worker.load(), 0);
    }

    #[tokio::test]
    async fn test_streaming_load_tracking() {
        use futures_util::StreamExt;
        use tokio::time::{sleep, Duration};

        let router = create_test_pd_router();

        let prefill_worker = create_test_worker(
            "http://prefill".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            true,
        );
        let decode_worker =
            create_test_worker("http://decode".to_string(), WorkerType::Decode, true);

        router.worker_registry.register(Arc::from(prefill_worker));
        router.worker_registry.register(Arc::from(decode_worker));

        let prefill_workers = router.worker_registry.get_prefill_workers();
        let decode_workers = router.worker_registry.get_decode_workers();

        let prefill_ref = prefill_workers[0].clone();
        let decode_ref = decode_workers[0].clone();

        assert_eq!(prefill_ref.load(), 0);
        assert_eq!(decode_ref.load(), 0);

        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let stream = UnboundedReceiverStream::new(rx);

        {
            let response = router.create_streaming_response(
                stream.map(Ok),
                StatusCode::OK,
                None,
                false,
                None,
                prefill_ref.clone(),
                decode_ref.clone(),
                None,
            );

            // Guards are now attached to response body, so load should be 1
            assert_eq!(prefill_ref.load(), 1);
            assert_eq!(decode_ref.load(), 1);

            tx.send(bytes::Bytes::from("test data")).unwrap();

            sleep(Duration::from_millis(10)).await;

            // Load still 1 while response body exists
            assert_eq!(prefill_ref.load(), 1);
            assert_eq!(decode_ref.load(), 1);

            drop(tx);

            // Response (and its body with guards) dropped here
            drop(response);
        }

        // Guards dropped when response dropped
        assert_eq!(prefill_ref.load(), 0);
        assert_eq!(decode_ref.load(), 0);
    }
}

#[cfg(test)]
mod pair_selection_tests {
    use super::*;
    use crate::core::BasicWorkerBuilder;

    fn worker(
        url: &str,
        worker_type: WorkerType,
        pair: Option<&str>,
        healthy: bool,
    ) -> Arc<dyn Worker> {
        let mut builder = BasicWorkerBuilder::new(url).worker_type(worker_type);
        if let Some(pair) = pair {
            builder = builder.label(PD_PAIR_LABEL, pair);
        }
        let worker = builder.build();
        worker.set_healthy(healthy);
        Arc::new(worker)
    }

    fn prefill(url: &str, pair: Option<&str>, healthy: bool) -> Arc<dyn Worker> {
        worker(
            url,
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            pair,
            healthy,
        )
    }

    fn decode(url: &str, pair: Option<&str>, healthy: bool) -> Arc<dyn Worker> {
        worker(url, WorkerType::Decode, pair, healthy)
    }

    fn urls(workers: &[Arc<dyn Worker>]) -> Vec<&str> {
        workers.iter().map(|w| w.url()).collect()
    }

    #[test]
    fn decode_stays_in_the_prefills_pod() {
        let decodes = vec![
            decode("http://10.0.0.1:8043", Some("pair-a"), true),
            decode("http://10.0.0.2:8043", Some("pair-b"), true),
            decode("http://10.0.0.9:8043", None, true),
        ];
        let p = prefill("http://10.0.0.2:8041", Some("pair-b"), true);
        assert_eq!(
            urls(&pair_decode_candidates(decodes.clone(), p.as_ref())),
            vec!["http://10.0.0.2:8043"]
        );
        // An unpaired prefill never takes a paired decode.
        let p = prefill("http://10.0.0.9:8041", None, true);
        assert_eq!(
            urls(&pair_decode_candidates(decodes, p.as_ref())),
            vec!["http://10.0.0.9:8043"]
        );
    }

    #[test]
    fn prefill_without_an_available_peer_is_not_selectable() {
        let prefills = vec![
            prefill("http://10.0.0.1:8041", Some("pair-a"), true),
            prefill("http://10.0.0.2:8041", Some("pair-b"), true),
            prefill("http://10.0.0.3:8041", Some("pair-c"), true),
            prefill("http://10.0.0.9:8041", None, true),
        ];
        let decodes = vec![
            decode("http://10.0.0.1:8043", Some("pair-a"), true),
            // pair-b's decode is unhealthy; pair-c has no decode at all.
            decode("http://10.0.0.2:8043", Some("pair-b"), false),
        ];
        assert_eq!(
            urls(&pair_prefill_candidates(prefills, &decodes)),
            vec!["http://10.0.0.1:8041", "http://10.0.0.9:8041"]
        );
    }

    #[test]
    fn unpaired_workers_select_as_before() {
        let prefills = vec![
            prefill("http://p1:8041", None, true),
            prefill("http://p2:8041", None, true),
        ];
        let decodes = vec![
            decode("http://d1:8043", None, true),
            decode("http://d2:8043", None, false),
        ];
        assert_eq!(
            urls(&pair_prefill_candidates(prefills.clone(), &decodes)).len(),
            2
        );
        assert_eq!(
            urls(&pair_decode_candidates(decodes, prefills[0].as_ref())).len(),
            2
        );
    }

    #[tokio::test]
    async fn select_pd_pair_never_crosses_pairs() {
        let worker_registry = Arc::new(WorkerRegistry::new());
        for (pair, ip) in [("pair-a", "10.0.0.1"), ("pair-b", "10.0.0.2")] {
            worker_registry.register(prefill(&format!("http://{ip}:8041"), Some(pair), true));
            worker_registry.register(decode(&format!("http://{ip}:8043"), Some(pair), true));
        }
        let router = PDRouter {
            worker_registry: worker_registry.clone(),
            policy_registry: Arc::new(PolicyRegistry::new(crate::config::PolicyConfig::RoundRobin)),
            client: Client::new(),
            retry_config: RetryConfig::default(),
            api_key: None,
            enable_igw: false,
            decode_gate: None,
            request_timeout: Duration::from_secs(600),
            prompt_encoder: None,
            prefill_busy_keep_affinity: false,
        };
        for _ in 0..8 {
            let (p, d) = router
                .select_pd_pair(None, None, None)
                .await
                .expect("a pair");
            assert_eq!(pd_pair_of(p.as_ref()), pd_pair_of(d.as_ref()));
            assert!(pd_pair_of(p.as_ref()).is_some());
        }
        // With pair-a's decode down, only pair-b serves.
        worker_registry
            .get_by_url("http://10.0.0.1:8043")
            .expect("registered")
            .set_healthy(false);
        for _ in 0..4 {
            let (p, d) = router
                .select_pd_pair(None, None, None)
                .await
                .expect("a pair");
            assert_eq!(p.url(), "http://10.0.0.2:8041");
            assert_eq!(d.url(), "http://10.0.0.2:8043");
        }
    }
}
