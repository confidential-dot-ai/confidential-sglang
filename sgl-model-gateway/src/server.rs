use std::{
    collections::HashSet,
    sync::{
        atomic::{AtomicBool, AtomicI64, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::{
    extract::{Path, Query, Request, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{delete, get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};
use smg_mesh::{
    rate_limit_window::RateLimitWindow, MeshServerConfig, MeshServerHandler, MeshSyncManager,
};
use tokio::{signal, spawn};
use tracing::{debug, error, info, warn, Level};
use wfaas::LoggingSubscriber;

#[cfg(feature = "wasm")]
use crate::wasm::route::{add_wasm_module, list_wasm_modules, remove_wasm_module};
use crate::{
    app_context::{install_crypto_provider, AppContext},
    config::{RouterConfig, RoutingMode},
    core::{
        job_queue::{JobQueue, JobQueueConfig},
        steps::{TokenizerConfigRequest, WorkflowEngines},
        worker::{Worker, WorkerType},
        worker_manager::WorkerManager,
        Job,
    },
    middleware::{self, AuthConfig, QueuedRequest},
    observability::{
        logging::{self, LoggingConfig},
        metrics::{self, Metrics, PrometheusConfig},
        otel_trace,
    },
    protocols::{
        chat::ChatCompletionRequest,
        classify::ClassifyRequest,
        completion::CompletionRequest,
        embedding::EmbeddingRequest,
        generate::GenerateRequest,
        messages::CreateMessageRequest,
        parser::{ParseFunctionCallRequest, SeparateReasoningRequest},
        rerank::V1RerankReqInput,
        responses::{ResponsesGetParams, ResponsesRequest},
        tokenize::{AddTokenizerRequest, DetokenizeRequest, TokenizeRequest},
        validated::ValidatedJson,
        worker_spec::{WorkerConfigRequest, WorkerUpdateRequest},
    },
    routers::{
        conversations,
        mesh::{
            get_app_config, get_cluster_status, get_global_rate_limit, get_global_rate_limit_stats,
            get_mesh_health, get_policy_state, get_policy_states, get_worker_state,
            get_worker_states, set_global_rate_limit, trigger_graceful_shutdown, update_app_config,
        },
        parse,
        router_manager::RouterManager,
        http::pd_router::pd_pair_of,
        tokenize, RouterTrait,
    },
    service_discovery::{start_service_discovery, ServiceDiscoveryConfig},
    tokenizer::TokenizerRegistry,
};
#[derive(Clone)]
pub struct AppState {
    pub router: Arc<dyn RouterTrait>,
    pub context: Arc<AppContext>,
    pub concurrency_queue_tx: Option<tokio::sync::mpsc::Sender<QueuedRequest>>,
    pub router_manager: Option<Arc<RouterManager>>,
    pub mesh_handler: Option<Arc<MeshServerHandler>>,
    pub mesh_sync_manager: Option<Arc<MeshSyncManager>>,
}

async fn parse_function_call(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ParseFunctionCallRequest>,
) -> Response {
    parse::parse_function_call(&state.context, &req).await
}

async fn parse_reasoning(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SeparateReasoningRequest>,
) -> Response {
    parse::parse_reasoning(&state.context, &req).await
}

async fn sink_handler() -> Response {
    StatusCode::NOT_FOUND.into_response()
}

async fn liveness() -> Response {
    (StatusCode::OK, "OK").into_response()
}

/// Whether the healthy workers can answer a request. A prefill/decode request
/// needs a prefill and a decode that the PD router would put together: the same
/// pair (PD_PAIR_LABEL; unpaired with unpaired) and, with IGW, the same model.
/// Any other healthy worker serves on its own.
fn can_serve(state: &AppState, healthy_workers: &[&Arc<dyn Worker>]) -> bool {
    let igw = state.context.router_config.enable_igw;
    let pd_mode = matches!(
        state.context.router_config.mode,
        RoutingMode::PrefillDecode { .. }
    );
    if !pd_mode && !igw {
        return !healthy_workers.is_empty();
    }
    fn group(w: &Arc<dyn Worker>, igw: bool) -> (Option<&str>, Option<&str>) {
        (igw.then(|| w.model_id()), pd_pair_of(w.as_ref()))
    }
    let mut prefill_groups = HashSet::new();
    for w in healthy_workers {
        match w.worker_type() {
            WorkerType::Prefill { .. } => {
                prefill_groups.insert(group(w, igw));
            }
            WorkerType::Decode => {}
            // Only an IGW router has a router for other workers.
            _ if igw => return true,
            _ => {}
        }
    }
    healthy_workers.iter().any(|w| {
        matches!(w.worker_type(), WorkerType::Decode) && prefill_groups.contains(&group(w, igw))
    })
}

async fn readiness(State(state): State<Arc<AppState>>) -> Response {
    let workers = state.context.worker_registry.get_all();
    let healthy_workers: Vec<_> = workers.iter().filter(|w| w.is_healthy()).collect();

    if can_serve(&state, &healthy_workers) {
        (
            StatusCode::OK,
            Json(json!({
                "status": "ready",
                "healthy_workers": healthy_workers.len(),
                "total_workers": workers.len()
            })),
        )
            .into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": "not ready",
                "reason": "insufficient healthy workers"
            })),
        )
            .into_response()
    }
}

async fn health(_state: State<Arc<AppState>>) -> Response {
    liveness().await
}

async fn health_generate(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let workers = state.context.worker_registry.get_all();
    let healthy_workers: Vec<_> = workers.iter().filter(|w| w.is_healthy()).collect();
    if !can_serve(&state, &healthy_workers) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            "insufficient healthy workers",
        )
            .into_response();
    }
    state.router.health_generate(req).await
}

async fn engine_metrics(State(state): State<Arc<AppState>>) -> Response {
    WorkerManager::get_engine_metrics(&state.context.worker_registry, &state.context.client)
        .await
        .into_response()
}

async fn get_server_info(State(state): State<Arc<AppState>>, req: Request) -> Response {
    state.router.get_server_info(req).await
}

async fn v1_models(State(state): State<Arc<AppState>>, req: Request) -> Response {
    state.router.get_models(req).await
}

async fn get_model_info(State(state): State<Arc<AppState>>, req: Request) -> Response {
    state.router.get_model_info(req).await
}

async fn generate(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(body): Json<GenerateRequest>,
) -> Response {
    let model_id = body.model.as_deref();
    state
        .router
        .route_generate(Some(&headers), &body, model_id)
        .await
}

/// 400 for a declined modality, naming the offending field so a caller does not
/// have to bisect a long conversation to find it.
fn video_rejected(param: String) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({"error": {
            "message": "video input is not accepted by this deployment",
            "type": "invalid_request_error",
            "param": param,
            "code": "video_not_supported",
        }})),
    )
        .into_response()
}

/// Images held by admitted requests whose responses are still open.
///
/// Process-global: every admitted image lands on the same workers. Worker
/// preprocessing load grows with the number of images handled concurrently,
/// which is why this bounds images rather than requests
/// (`max_concurrent_requests` already does that).
static IMAGE_INFLIGHT: AtomicI64 = AtomicI64::new(0);

/// Image area in flight, in pixels.
///
/// Preprocessing cost scales with area, not with how many files were attached.
static IMAGE_PIXELS_INFLIGHT: AtomicI64 = AtomicI64::new(0);

/// `Retry-After` on an image-capacity rejection.
///
/// Slots free as soon as an image-carrying response finishes, so a shorter
/// hint than the request-admission one is appropriate.
const IMAGE_RETRY_AFTER_SECONDS: u64 = 2;

/// Image slots held by one request; released when dropped.
///
/// Must outlive the response body: a streaming response returns from the
/// handler long before the worker is done with the images, so the guard is
/// threaded into the body (see `hold_image_slots`) and released only when
/// the body is consumed or dropped. A request that fails before routing
/// drops it on the way out, which releases the same way.
#[derive(Debug)]
struct ImageSlotGuard {
    counter: &'static AtomicI64,
    images: i64,
    pixel_counter: &'static AtomicI64,
    pixels: i64,
}

impl Drop for ImageSlotGuard {
    fn drop(&mut self) {
        if self.images > 0 {
            let previous = self.counter.fetch_sub(self.images, Ordering::AcqRel);
            Metrics::set_image_inflight(previous - self.images);
        }
        if self.pixels > 0 {
            let previous = self.pixel_counter.fetch_sub(self.pixels, Ordering::AcqRel);
            Metrics::set_image_pixels_inflight(previous - self.pixels);
        }
    }
}

/// Reserve `amount` against `counter` without exceeding `limit`.
///
/// A CAS loop rather than fetch_add-then-check so a refused request never
/// briefly inflates the count and refuses a neighbour that would have fit.
/// `Ok` carries the new total, `Err` the headroom that was free at the time.
fn try_reserve(counter: &'static AtomicI64, amount: i64, limit: i64) -> Result<i64, i64> {
    match counter.fetch_update(Ordering::AcqRel, Ordering::Acquire, |inflight| {
        inflight.checked_add(amount).filter(|total| *total <= limit)
    }) {
        Ok(previous) => Ok(previous + amount),
        Err(inflight) => Err((limit - inflight).max(0)),
    }
}

/// A request that did not fit under an image ceiling.
///
/// Rendered as a 429 with the same body shape and `Retry-After` as the
/// request-admission rejection, so a client's existing backoff handles both.
/// The two variants are reported separately because they mean different
/// things operationally: a count refusal is a busy endpoint, an area refusal
/// is traffic heavy enough to threaten base-GPU memory.
#[derive(Debug)]
enum ImageCapacityExceeded {
    Count { images: i64, free: i64, limit: i64 },
    Area { pixels: i64, free: i64, limit: i64 },
}

impl IntoResponse for ImageCapacityExceeded {
    fn into_response(self) -> Response {
        let message = match self {
            Self::Count {
                images,
                free,
                limit,
            } => format!(
                "request carries {images} image(s) but only {free} of {limit} image slots are free on this endpoint; retry shortly"
            ),
            Self::Area {
                pixels,
                free,
                limit,
            } => format!(
                "request carries {:.1} MP of image data but only {:.1} of {:.1} MP are free on this endpoint; retry shortly",
                pixels as f64 / 1e6,
                free as f64 / 1e6,
                limit as f64 / 1e6
            ),
        };
        crate::routers::error::too_many_requests(
            "image_capacity_exceeded",
            message,
            IMAGE_RETRY_AFTER_SECONDS,
        )
    }
}

/// A request carrying more images than the endpoint declares it accepts.
///
/// Distinct from the capacity ceilings: those are about what is in flight right
/// now and clear on their own, so they answer 429. This is a property of the
/// request itself -- retrying changes nothing -- so it answers 400.
#[derive(Debug)]
struct ImagesPerRequestExceeded {
    images: i64,
    limit: i64,
}

impl IntoResponse for ImagesPerRequestExceeded {
    fn into_response(self) -> Response {
        crate::routers::error::bad_request(
            "images_per_request_exceeded",
            format!(
                "request carries {} image(s) but this endpoint accepts at most {} per request",
                self.images, self.limit
            ),
        )
    }
}

/// Reject a request that exceeds the declared per-request image maximum.
///
/// The in-flight ceilings alone leave behaviour load-dependent: a 399-image
/// request is admitted on an idle endpoint and refused on a busy one, and the
/// admitted case is a single allocation larger than anything the spec
/// contemplates. Cap it explicitly so the boundary is a property of the
/// endpoint rather than of the moment.
fn admit_images_per_request(
    config: &RouterConfig,
    images: usize,
) -> Result<(), ImagesPerRequestExceeded> {
    let limit = config.max_images_per_request;
    if limit <= 0 {
        return Ok(());
    }
    let images = i64::try_from(images).unwrap_or(i64::MAX);
    if images > limit {
        return Err(ImagesPerRequestExceeded { images, limit });
    }
    Ok(())
}

/// Admit a request carrying `images` image parts covering `pixels` of area.
///
/// Two ceilings, because one cannot do the job: 200 thumbnails and 200
/// full-resolution photographs are the same count and ~14x apart in
/// preprocessing cost.
///
/// `Ok(None)` when both limits are off or the request carries no images, so
/// text traffic is never touched. Count is reserved first and rolls back
/// through `Drop` if the area check then refuses.
fn admit_images(
    config: &RouterConfig,
    images: usize,
    pixels: u64,
    endpoint: &'static str,
) -> Result<Option<ImageSlotGuard>, ImageCapacityExceeded> {
    let count_limit = config.max_inflight_images;
    let area_limit = config.max_inflight_megapixels.saturating_mul(1_000_000);
    if images == 0 || (count_limit <= 0 && area_limit <= 0) {
        return Ok(None);
    }
    let images = i64::try_from(images).unwrap_or(i64::MAX);
    let pixels = i64::try_from(pixels).unwrap_or(i64::MAX);

    let mut guard = ImageSlotGuard {
        counter: &IMAGE_INFLIGHT,
        images: 0,
        pixel_counter: &IMAGE_PIXELS_INFLIGHT,
        pixels: 0,
    };

    if count_limit > 0 {
        match try_reserve(&IMAGE_INFLIGHT, images, count_limit) {
            Ok(total) => {
                guard.images = images;
                Metrics::set_image_inflight(total);
            }
            Err(free) => {
                Metrics::record_image_rejected(endpoint);
                debug!(
                    "Image admission: refused {endpoint} request carrying {images} image(s), {free} of {count_limit} slots free"
                );
                return Err(ImageCapacityExceeded::Count {
                    images,
                    free,
                    limit: count_limit,
                });
            }
        }
    }

    if area_limit > 0 {
        match try_reserve(&IMAGE_PIXELS_INFLIGHT, pixels, area_limit) {
            Ok(total) => {
                guard.pixels = pixels;
                Metrics::set_image_pixels_inflight(total);
            }
            Err(free) => {
                Metrics::record_image_rejected(endpoint);
                debug!(
                    "Image admission: refused {endpoint} request carrying {pixels} px of image area, {free} of {area_limit} px free"
                );
                // `guard` drops on the way out, returning the slots above.
                return Err(ImageCapacityExceeded::Area {
                    pixels,
                    free,
                    limit: area_limit,
                });
            }
        }
    }

    Ok(Some(guard))
}

/// Keep `guard` alive for as long as the response body.
///
/// The guard is moved into a frame mapper on the body, so it is dropped --
/// and the slots released -- when the body is fully streamed or the client
/// goes away, not when the handler returns.
fn hold_image_slots(response: Response, guard: Option<ImageSlotGuard>) -> Response {
    let Some(guard) = guard else {
        return response;
    };
    response.map(|body| {
        axum::body::Body::new(http_body_util::BodyExt::map_frame(body, move |frame| {
            let _hold = &guard;
            frame
        }))
    })
}

async fn v1_chat_completions(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    ValidatedJson(body): ValidatedJson<ChatCompletionRequest>,
) -> Response {
    // Refused here rather than at the worker: the deployment has declared it
    // does not take video, so the request must not reach a decoder at all.
    if state.context.router_config.reject_video {
        if let Some(index) = crate::media_policy::first_video_message(&body.messages) {
            return video_rejected(format!("messages[{index}]"));
        }
    }

    // Reserved before routing so an over-ceiling request never reaches a
    // worker, and held until the body is done so a streaming response counts
    // for its whole lifetime.
    let image_count = crate::media_policy::count_image_parts(&body.messages);
    if let Err(refused) = admit_images_per_request(&state.context.router_config, image_count) {
        return refused.into_response();
    }
    let image_slots = match admit_images(
        &state.context.router_config,
        image_count,
        crate::media_policy::sum_image_pixels(
            &body.messages,
            state.context.router_config.unmeasured_image_pixels(),
        ),
        "chat",
    ) {
        Ok(slots) => slots,
        Err(refused) => return refused.into_response(),
    };

    let response = state
        .router
        .route_chat(Some(&headers), &body, Some(&body.model))
        .await;
    hold_image_slots(response, image_slots)
}

async fn v1_completions(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(body): Json<CompletionRequest>,
) -> Response {
    state
        .router
        .route_completion(Some(&headers), &body, Some(&body.model))
        .await
}

async fn v1_rerank(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(body): Json<V1RerankReqInput>,
) -> Response {
    let rerank_body = &body.into();
    state
        .router
        .route_rerank(Some(&headers), rerank_body, Some(&rerank_body.model))
        .await
}

async fn v1_messages(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(body): Json<CreateMessageRequest>,
) -> Response {
    let config = &state.context.router_config;
    let (image_count, image_pixels) =
        crate::media_policy::messages_image_usage(&body.messages, config.unmeasured_image_pixels());
    if let Err(refused) = admit_images_per_request(config, image_count) {
        return refused.into_response();
    }
    let image_slots = match admit_images(config, image_count, image_pixels, "messages") {
        Ok(slots) => slots,
        Err(refused) => return refused.into_response(),
    };
    let response = state
        .router
        .route_messages(Some(&headers), &body, Some(&body.model))
        .await;
    hold_image_slots(response, image_slots)
}

async fn v1_responses(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    ValidatedJson(body): ValidatedJson<ResponsesRequest>,
) -> Response {
    state
        .router
        .route_responses(Some(&headers), &body, Some(&body.model))
        .await
}

async fn v1_embeddings(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(body): Json<EmbeddingRequest>,
) -> Response {
    state
        .router
        .route_embeddings(Some(&headers), &body, Some(&body.model))
        .await
}

async fn v1_classify(
    State(state): State<Arc<AppState>>,
    headers: http::HeaderMap,
    Json(body): Json<ClassifyRequest>,
) -> Response {
    state
        .router
        .route_classify(Some(&headers), &body, Some(&body.model))
        .await
}

async fn v1_responses_get(
    State(state): State<Arc<AppState>>,
    Path(response_id): Path<String>,
    headers: http::HeaderMap,
    Query(params): Query<ResponsesGetParams>,
) -> Response {
    state
        .router
        .get_response(Some(&headers), &response_id, &params)
        .await
}

async fn v1_responses_cancel(
    State(state): State<Arc<AppState>>,
    Path(response_id): Path<String>,
    headers: http::HeaderMap,
) -> Response {
    state
        .router
        .cancel_response(Some(&headers), &response_id)
        .await
}

async fn v1_responses_delete(
    State(state): State<Arc<AppState>>,
    Path(response_id): Path<String>,
    headers: http::HeaderMap,
) -> Response {
    state
        .router
        .delete_response(Some(&headers), &response_id)
        .await
}

async fn v1_responses_list_input_items(
    State(state): State<Arc<AppState>>,
    Path(response_id): Path<String>,
    headers: http::HeaderMap,
) -> Response {
    state
        .router
        .list_response_input_items(Some(&headers), &response_id)
        .await
}

async fn v1_conversations_create(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    conversations::create_conversation(&state.context.conversation_storage, body).await
}

async fn v1_conversations_get(
    State(state): State<Arc<AppState>>,
    Path(conversation_id): Path<String>,
) -> Response {
    conversations::get_conversation(&state.context.conversation_storage, &conversation_id).await
}

async fn v1_conversations_update(
    State(state): State<Arc<AppState>>,
    Path(conversation_id): Path<String>,
    Json(body): Json<Value>,
) -> Response {
    conversations::update_conversation(&state.context.conversation_storage, &conversation_id, body)
        .await
}

async fn v1_conversations_delete(
    State(state): State<Arc<AppState>>,
    Path(conversation_id): Path<String>,
) -> Response {
    conversations::delete_conversation(&state.context.conversation_storage, &conversation_id).await
}

#[derive(Deserialize, Default)]
struct ListItemsQuery {
    limit: Option<usize>,
    order: Option<String>,
    after: Option<String>,
}

async fn v1_conversations_list_items(
    State(state): State<Arc<AppState>>,
    Path(conversation_id): Path<String>,
    Query(ListItemsQuery {
        limit,
        order,
        after,
    }): Query<ListItemsQuery>,
) -> Response {
    conversations::list_conversation_items(
        &state.context.conversation_storage,
        &state.context.conversation_item_storage,
        &conversation_id,
        limit,
        order.as_deref(),
        after.as_deref(),
    )
    .await
}

#[derive(Deserialize, Default)]
struct GetItemQuery {
    /// Additional fields to include in response (not yet implemented)
    include: Option<Vec<String>>,
}

async fn v1_conversations_create_items(
    State(state): State<Arc<AppState>>,
    Path(conversation_id): Path<String>,
    Json(body): Json<Value>,
) -> Response {
    conversations::create_conversation_items(
        &state.context.conversation_storage,
        &state.context.conversation_item_storage,
        &conversation_id,
        body,
    )
    .await
}

async fn v1_conversations_get_item(
    State(state): State<Arc<AppState>>,
    Path((conversation_id, item_id)): Path<(String, String)>,
    Query(query): Query<GetItemQuery>,
) -> Response {
    conversations::get_conversation_item(
        &state.context.conversation_storage,
        &state.context.conversation_item_storage,
        &conversation_id,
        &item_id,
        query.include,
    )
    .await
}

async fn v1_conversations_delete_item(
    State(state): State<Arc<AppState>>,
    Path((conversation_id, item_id)): Path<(String, String)>,
) -> Response {
    conversations::delete_conversation_item(
        &state.context.conversation_storage,
        &state.context.conversation_item_storage,
        &conversation_id,
        &item_id,
    )
    .await
}

#[derive(Deserialize)]
struct SetAdmissionRequest {
    max_concurrent: f64,
}

fn admission_snapshot(state: &AppState) -> Value {
    match &state.context.rate_limiter {
        Some(bucket) => json!({
            "enabled": true,
            "max_concurrent": bucket.capacity(),
            "in_flight": bucket.in_flight(),
        }),
        None => json!({
            "enabled": false,
            "detail": "router started without --max-concurrent-requests; \
                       admission limiting is disabled and cannot be enabled at runtime",
        }),
    }
}

async fn get_admission(State(state): State<Arc<AppState>>) -> Response {
    Json(admission_snapshot(&state)).into_response()
}

/// Retune the admission ceiling. Lowering it never aborts in-flight requests:
/// concurrency drains to the new ceiling as they complete.
async fn set_admission(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SetAdmissionRequest>,
) -> Response {
    if !req.max_concurrent.is_finite() || req.max_concurrent < 1.0 {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "max_concurrent must be a finite number >= 1"})),
        )
            .into_response();
    }

    let Some(bucket) = state.context.rate_limiter.as_ref() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(admission_snapshot(&state)),
        )
            .into_response();
    };

    let previous = bucket.capacity();
    bucket.set_capacity(req.max_concurrent);
    info!(
        "Admission limit changed {} -> {} via /admission",
        previous, req.max_concurrent
    );
    // Also sampled on the admission path, but that only runs when a request is
    // admitted; without this an idle router reports the old ceiling until the
    // next request arrives.
    Metrics::set_admission_state(bucket.capacity(), bucket.in_flight());

    Json(json!({
        "enabled": true,
        "previous_max_concurrent": previous,
        "max_concurrent": bucket.capacity(),
        "in_flight": bucket.in_flight(),
    }))
    .into_response()
}

async fn flush_cache(State(state): State<Arc<AppState>>, _req: Request) -> Response {
    WorkerManager::flush_cache_all(&state.context.worker_registry, &state.context.client)
        .await
        .into_response()
}

async fn get_loads(State(state): State<Arc<AppState>>, _req: Request) -> Response {
    WorkerManager::get_all_worker_loads(&state.context.worker_registry, &state.context.client)
        .await
        .into_response()
}

async fn create_worker(
    State(state): State<Arc<AppState>>,
    Json(config): Json<WorkerConfigRequest>,
) -> Response {
    match state.context.worker_service.create_worker(config).await {
        Ok(result) => result.into_response(),
        Err(err) => err.into_response(),
    }
}

async fn list_workers_rest(State(state): State<Arc<AppState>>) -> Response {
    state.context.worker_service.list_workers().into_response()
}

async fn get_worker(
    State(state): State<Arc<AppState>>,
    Path(worker_id_raw): Path<String>,
) -> Response {
    match state.context.worker_service.get_worker(&worker_id_raw) {
        Ok(result) => result.into_response(),
        Err(err) => err.into_response(),
    }
}

async fn drain_worker(State(state): State<Arc<AppState>>, Path(raw): Path<String>) -> Response {
    let id = crate::core::worker_registry::WorkerId::from_string(raw);
    match state.context.worker_registry.begin_drain(&id) {
        Some((url, active)) => Json(json!({"worker_id": id.as_str(), "url": url, "draining": true, "active_requests": active})).into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn model_routes_status(State(state): State<Arc<AppState>>) -> Response {
    Json(state.context.worker_registry.model_routes_status()).into_response()
}

async fn model_routes(State(state): State<Arc<AppState>>) -> Response {
    Json(state.context.worker_registry.model_routes()).into_response()
}

async fn drain_worker_status(
    State(state): State<Arc<AppState>>,
    Path(raw): Path<String>,
) -> Response {
    let id = crate::core::worker_registry::WorkerId::from_string(raw);
    match state.context.worker_registry.drain_status(&id) {
        Some((url, active)) => Json(json!({"worker_id": id.as_str(), "url": url, "draining": true, "active_requests": active})).into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}
async fn resume_worker(State(state): State<Arc<AppState>>, Path(raw): Path<String>) -> Response {
    let id = crate::core::worker_registry::WorkerId::from_string(raw);
    if state.context.worker_registry.finish_drain(&id) {
        StatusCode::NO_CONTENT.into_response()
    } else {
        StatusCode::CONFLICT.into_response()
    }
}

async fn delete_worker(
    State(state): State<Arc<AppState>>,
    Path(worker_id_raw): Path<String>,
) -> Response {
    match state
        .context
        .worker_service
        .delete_worker(&worker_id_raw)
        .await
    {
        Ok(result) => result.into_response(),
        Err(err) => err.into_response(),
    }
}

async fn update_worker(
    State(state): State<Arc<AppState>>,
    Path(worker_id_raw): Path<String>,
    Json(update): Json<WorkerUpdateRequest>,
) -> Response {
    match state
        .context
        .worker_service
        .update_worker(&worker_id_raw, update)
        .await
    {
        Ok(result) => result.into_response(),
        Err(err) => err.into_response(),
    }
}

// ============================================================================
// Tokenize / Detokenize Handlers
// ============================================================================

async fn v1_tokenize(
    State(state): State<Arc<AppState>>,
    Json(request): Json<TokenizeRequest>,
) -> Response {
    tokenize::tokenize(&state.context.tokenizer_registry, request).await
}

async fn v1_detokenize(
    State(state): State<Arc<AppState>>,
    Json(request): Json<DetokenizeRequest>,
) -> Response {
    tokenize::detokenize(&state.context.tokenizer_registry, request).await
}

async fn v1_tokenizers_add(
    State(state): State<Arc<AppState>>,
    Json(request): Json<AddTokenizerRequest>,
) -> Response {
    tokenize::add_tokenizer(&state.context, request).await
}

async fn v1_tokenizers_list(State(state): State<Arc<AppState>>) -> Response {
    tokenize::list_tokenizers(&state.context.tokenizer_registry).await
}

async fn v1_tokenizers_get(
    State(state): State<Arc<AppState>>,
    Path(tokenizer_id): Path<String>,
) -> Response {
    tokenize::get_tokenizer_info(&state.context, &tokenizer_id).await
}

async fn v1_tokenizers_status(
    State(state): State<Arc<AppState>>,
    Path(tokenizer_id): Path<String>,
) -> Response {
    tokenize::get_tokenizer_status(&state.context, &tokenizer_id).await
}

async fn v1_tokenizers_remove(
    State(state): State<Arc<AppState>>,
    Path(tokenizer_id): Path<String>,
) -> Response {
    tokenize::remove_tokenizer(&state.context, &tokenizer_id).await
}

/// Default HTTP/2 SETTINGS_MAX_CONCURRENT_STREAMS. Shared by the Rust CLI and
/// the PyO3 binding so the two entry points cannot drift apart. 1024 clears the
/// largest gateway inference concurrency seen in practice with headroom.
pub const DEFAULT_HTTP2_MAX_CONCURRENT_STREAMS: u32 = 1024;

pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub router_config: RouterConfig,
    pub max_payload_size: usize,
    pub log_dir: Option<String>,
    pub log_level: Option<String>,
    pub json_log: bool,
    pub service_discovery_config: Option<ServiceDiscoveryConfig>,
    pub prometheus_config: Option<PrometheusConfig>,
    pub request_timeout_secs: u64,
    pub request_id_headers: Option<Vec<String>>,
    pub shutdown_grace_period_secs: u64,
    /// HTTP/2 SETTINGS_MAX_CONCURRENT_STREAMS the server advertises. The
    /// gateway reaches the router over a single h2 connection, so hyper's
    /// default of 200 silently caps the whole cluster; this must be at least
    /// the gateway's inference concurrency. The default of 1024 clears the
    /// largest gateway concurrency seen in practice with headroom; it does not
    /// replace `max_concurrent_requests`, which still bounds in-flight requests
    /// inside the router -- raising this only moves queueing off the h2
    /// connection and onto that admission limit. It bounds only HTTP/2
    /// connections (h2c or ALPN-negotiated h2); direct HTTP/1.1 clients such as
    /// curl or Python requests are unaffected. The limit is per h2 connection,
    /// and 0 is rejected at startup because it would refuse every HTTP/2 stream.
    pub http2_max_concurrent_streams: u32,
    /// Control plane authentication configuration
    pub control_plane_auth: Option<crate::auth::ControlPlaneAuthConfig>,
    pub mesh_server_config: Option<MeshServerConfig>,
}

pub fn build_app(
    app_state: Arc<AppState>,
    auth_config: AuthConfig,
    control_plane_auth_state: Option<crate::auth::ControlPlaneAuthState>,
    max_payload_size: usize,
    request_id_headers: Vec<String>,
    cors_allowed_origins: Vec<String>,
) -> Router {
    let protected_routes = Router::new()
        .route("/generate", post(generate))
        .route("/v1/chat/completions", post(v1_chat_completions))
        .route("/v1/completions", post(v1_completions))
        .route("/v1/rerank", post(v1_rerank))
        .route("/v1/messages", post(v1_messages))
        .route("/v1/responses", post(v1_responses))
        .route("/v1/embeddings", post(v1_embeddings))
        .route("/v1/classify", post(v1_classify))
        .route("/v1/responses/{response_id}", get(v1_responses_get))
        .route(
            "/v1/responses/{response_id}/cancel",
            post(v1_responses_cancel),
        )
        .route("/v1/responses/{response_id}", delete(v1_responses_delete))
        .route(
            "/v1/responses/{response_id}/input_items",
            get(v1_responses_list_input_items),
        )
        .route("/v1/conversations", post(v1_conversations_create))
        .route(
            "/v1/conversations/{conversation_id}",
            get(v1_conversations_get)
                .post(v1_conversations_update)
                .delete(v1_conversations_delete),
        )
        .route(
            "/v1/conversations/{conversation_id}/items",
            get(v1_conversations_list_items).post(v1_conversations_create_items),
        )
        .route(
            "/v1/conversations/{conversation_id}/items/{item_id}",
            get(v1_conversations_get_item).delete(v1_conversations_delete_item),
        )
        // Tokenize / Detokenize endpoints
        .route("/v1/tokenize", post(v1_tokenize))
        .route("/v1/detokenize", post(v1_detokenize))
        .route_layer(axum::middleware::from_fn_with_state(
            app_state.clone(),
            middleware::concurrency_limit_middleware,
        ))
        .route_layer(axum::middleware::from_fn_with_state(
            auth_config.clone(),
            middleware::auth_middleware,
        ));
    #[cfg(feature = "wasm")]
    let protected_routes = protected_routes.route_layer(axum::middleware::from_fn_with_state(
        app_state.clone(),
        middleware::wasm_middleware,
    ));

    let public_routes = Router::new()
        .route("/liveness", get(liveness))
        .route("/readiness", get(readiness))
        .route("/health", get(health))
        .route("/health_generate", get(health_generate))
        .route("/engine_metrics", get(engine_metrics))
        .route("/v1/models", get(v1_models))
        .route("/model_info", get(get_model_info))
        // TODO: Remove `/get_model_info` alias after one release-cycle deprecation window.
        .route("/get_model_info", get(get_model_info))
        .route("/server_info", get(get_server_info))
        // TODO: Remove `/get_server_info` alias after one release-cycle deprecation window.
        .route("/get_server_info", get(get_server_info));

    // Build admin routes with control plane auth if configured, otherwise use simple API key auth
    let admin_routes = Router::new()
        .route("/flush_cache", post(flush_cache))
        .route("/admission", get(get_admission).post(set_admission))
        .route("/v1/loads", get(get_loads))
        // TODO: Remove `/get_loads` alias after one release-cycle deprecation window.
        .route("/get_loads", get(get_loads))
        .route("/parse/function_call", post(parse_function_call))
        .route("/parse/reasoning", post(parse_reasoning))
        // Tokenizer management endpoints
        .route(
            "/v1/tokenizers",
            post(v1_tokenizers_add).get(v1_tokenizers_list),
        )
        .route(
            "/v1/tokenizers/{tokenizer_id}",
            get(v1_tokenizers_get).delete(v1_tokenizers_remove),
        )
        .route(
            "/v1/tokenizers/{tokenizer_id}/status",
            get(v1_tokenizers_status),
        );
    #[cfg(feature = "wasm")]
    let admin_routes = admin_routes
        .route("/wasm", post(add_wasm_module))
        .route("/wasm/{module_uuid}", delete(remove_wasm_module))
        .route("/wasm", get(list_wasm_modules));

    // Build worker routes
    let worker_routes = Router::new()
        .route("/model-routes", get(model_routes))
        .route("/model-routes/status", get(model_routes_status))
        .route(
            "/workers/{worker_id}/drain",
            post(drain_worker)
                .get(drain_worker_status)
                .delete(resume_worker),
        )
        .route("/workers", post(create_worker).get(list_workers_rest))
        .route(
            "/workers/{worker_id}",
            get(get_worker).put(update_worker).delete(delete_worker),
        );

    // Apply authentication middleware to control plane routes
    let apply_control_plane_auth = |routes: Router<Arc<AppState>>| {
        if let Some(ref cp_state) = control_plane_auth_state {
            routes.route_layer(axum::middleware::from_fn_with_state(
                cp_state.clone(),
                crate::auth::control_plane_auth_middleware,
            ))
        } else {
            routes.route_layer(axum::middleware::from_fn_with_state(
                auth_config.clone(),
                middleware::auth_middleware,
            ))
        }
    };
    let admin_routes = apply_control_plane_auth(admin_routes);
    let worker_routes = apply_control_plane_auth(worker_routes);

    // HA management routes
    let mesh_routes = Router::new()
        .route("/ha/status", get(get_cluster_status))
        .route("/ha/health", get(get_mesh_health))
        .route("/ha/workers", get(get_worker_states))
        .route("/ha/workers/{worker_id}", get(get_worker_state))
        .route("/ha/policies", get(get_policy_states))
        .route("/ha/policies/{model_id}", get(get_policy_state))
        .route("/ha/config/{key}", get(get_app_config))
        .route("/ha/config", post(update_app_config))
        .route("/ha/rate-limit", post(set_global_rate_limit))
        .route("/ha/rate-limit", get(get_global_rate_limit))
        .route("/ha/rate-limit/stats", get(get_global_rate_limit_stats))
        .route("/ha/shutdown", post(trigger_graceful_shutdown))
        .route_layer(axum::middleware::from_fn_with_state(
            auth_config.clone(),
            middleware::auth_middleware,
        ));

    Router::new()
        .merge(protected_routes)
        .merge(public_routes)
        .merge(admin_routes)
        .merge(worker_routes)
        .merge(mesh_routes)
        .layer(axum::extract::DefaultBodyLimit::max(max_payload_size))
        .layer(tower_http::limit::RequestBodyLimitLayer::new(
            max_payload_size,
        ))
        .layer(middleware::create_logging_layer())
        .layer(middleware::HttpMetricsLayer::new(
            app_state.context.inflight_tracker.clone(),
        ))
        .layer(middleware::RequestIdLayer::new(request_id_headers))
        .layer(create_cors_layer(cors_allowed_origins))
        .fallback(sink_handler)
        .with_state(app_state)
}

/// Apply the HTTP/2 limits shared by the plaintext and TLS bind paths. One h2
/// connection carries the whole gateway, so the advertised
/// SETTINGS_MAX_CONCURRENT_STREAMS caps cluster-wide request concurrency; both
/// bind paths route through here so the cap can only be set in one place.
fn apply_http2_limits<A: axum_server::Address, T>(server: &mut axum_server::Server<A, T>, max_concurrent_streams: u32) {
    server
        .http_builder()
        .http2()
        .max_concurrent_streams(max_concurrent_streams);
}

pub async fn startup(config: ServerConfig) -> Result<(), Box<dyn std::error::Error>> {
    static LOGGING_INITIALIZED: AtomicBool = AtomicBool::new(false);
    install_crypto_provider();

    if let Some(trace_config) = &config.router_config.trace_config {
        otel_trace::otel_tracing_init(
            trace_config.enable_trace,
            Some(&trace_config.otlp_traces_endpoint),
        )?;
    }

    let _log_guard = if !LOGGING_INITIALIZED.swap(true, Ordering::SeqCst) {
        Some(logging::init_logging(
            LoggingConfig {
                level: config
                    .log_level
                    .as_deref()
                    .and_then(|s| match s.to_uppercase().parse::<Level>() {
                        Ok(l) => Some(l),
                        Err(_) => {
                            warn!("Invalid log level string: '{s}'. Defaulting to INFO.");
                            None
                        }
                    })
                    .unwrap_or(Level::INFO),
                json_format: config.json_log,
                log_dir: config.log_dir.clone(),
                colorize: true,
                log_file_name: "smg".to_string(),
                log_targets: None,
            },
            config.router_config.trace_config.clone(),
        ))
    } else {
        None
    };

    if let Some(prometheus_config) = &config.prometheus_config {
        metrics::start_prometheus(prometheus_config.clone());
    }

    let (mesh_handler, mesh_sync_manager) = if let Some(mesh_server_config) =
        &config.mesh_server_config
    {
        // Create HA sync manager with stores first
        use smg_mesh::{partition::PartitionDetector, stores::StateStores, sync::MeshSyncManager};
        let stores = Arc::new(StateStores::with_self_name(
            mesh_server_config.self_name.clone(),
        ));
        let sync_manager = Arc::new(MeshSyncManager::new(
            stores.clone(),
            mesh_server_config.self_name.clone(),
        ));

        // Create partition detector
        let partition_detector = Arc::new(PartitionDetector::default());

        // Initialize rate-limit hash ring with current membership
        sync_manager.update_rate_limit_membership();

        // Start rate limit window reset task
        let window_manager = RateLimitWindow::new(sync_manager.clone(), 1); // Reset every 1 second
        spawn(async move {
            window_manager.start_reset_task().await;
        });

        // Create mesh server builder and build with stores
        use smg_mesh::service::MeshServerBuilder;
        let builder = MeshServerBuilder::new(
            mesh_server_config.self_name.clone(),
            mesh_server_config.self_addr,
            mesh_server_config.init_peer,
        );
        let (mesh_server, handler) = builder.build_with_stores(Some(stores.clone()));

        // Spawn the mesh server with stores and partition detector
        let stores_for_server = stores.clone();
        let sync_manager_for_server = sync_manager.clone();
        let partition_detector_for_server = partition_detector.clone();
        spawn(async move {
            if let Err(e) = mesh_server
                .start_serve_with_stores(
                    Some(stores_for_server),
                    Some(sync_manager_for_server),
                    Some(partition_detector_for_server),
                )
                .await
            {
                tracing::error!("Mesh server failed: {}", e);
            }
        });

        (Some(Arc::new(handler)), Some(sync_manager))
    } else {
        (None, None)
    };

    info!(
        "Starting router on {}:{} | mode: {:?} | policy: {:?} | max_payload: {}MB",
        config.host,
        config.port,
        config.router_config.mode,
        config.router_config.policy,
        config.max_payload_size / (1024 * 1024)
    );

    let app_context = Arc::new(
        AppContext::from_config(config.router_config.clone(), config.request_timeout_secs).await?,
    );

    if config.prometheus_config.is_some() {
        app_context.inflight_tracker.start_sampler(20);
    }

    let weak_context = Arc::downgrade(&app_context);
    let worker_job_queue = JobQueue::new(JobQueueConfig::default(), weak_context);
    app_context
        .worker_job_queue
        .set(worker_job_queue)
        .expect("JobQueue should only be initialized once");

    // Initialize typed workflow engines
    let engines = WorkflowEngines::new(&config.router_config);

    // Subscribe logging to all workflow engines
    engines.subscribe_all(Arc::new(LoggingSubscriber)).await;

    app_context
        .workflow_engines
        .set(engines)
        .expect("WorkflowEngines should only be initialized once");
    debug!(
        "Workflow engines initialized (health check timeout: {}s)",
        config.router_config.health_check.timeout_secs
    );

    // Submit startup tokenizer job if tokenizer path is configured
    // This runs before worker initialization to ensure tokenizer is available
    if let Some(tokenizer_source) = config
        .router_config
        .tokenizer_path
        .as_ref()
        .or(config.router_config.model_path.as_ref())
    {
        info!("Loading startup tokenizer from: {}", tokenizer_source);

        let job_queue = app_context
            .worker_job_queue
            .get()
            .expect("JobQueue should be initialized");

        let tokenizer_config = TokenizerConfigRequest {
            id: TokenizerRegistry::generate_id(),
            name: tokenizer_source.clone(),
            source: tokenizer_source.clone(),
            chat_template_path: config.router_config.chat_template.clone(),
            cache_config: config.router_config.tokenizer_cache.to_option(),
            fail_on_duplicate: false,
        };

        let job = Job::AddTokenizer {
            config: Box::new(tokenizer_config),
        };

        job_queue
            .submit(job)
            .await
            .map_err(|e| format!("Failed to submit startup tokenizer job: {}", e))?;

        info!("Startup tokenizer job submitted (will complete in background)");
    }

    info!(
        "Initializing workers for routing mode: {:?}",
        config.router_config.mode
    );

    // Submit worker initialization job to queue
    let job_queue = app_context
        .worker_job_queue
        .get()
        .expect("JobQueue should be initialized");
    let job = Job::InitializeWorkersFromConfig {
        router_config: Box::new(config.router_config.clone()),
    };
    job_queue
        .submit(job)
        .await
        .map_err(|e| format!("Failed to submit worker initialization job: {}", e))?;

    info!("Worker initialization job submitted (will complete in background)");

    if let Some(mcp_config) = &config.router_config.mcp_config {
        info!("Found {} MCP server(s) in config", mcp_config.servers.len());
        let mcp_job = Job::InitializeMcpServers {
            mcp_config: Box::new(mcp_config.clone()),
        };
        job_queue
            .submit(mcp_job)
            .await
            .map_err(|e| format!("Failed to submit MCP initialization job: {}", e))?;
    } else {
        info!("No MCP config provided, skipping MCP server initialization");
    }

    // Start background refresh for ALL MCP servers (static + dynamic in LRU cache)
    if let Some(mcp_manager) = app_context.mcp_manager.get() {
        let refresh_interval = Duration::from_secs(600); // 10 minutes
        let _refresh_handle =
            Arc::clone(mcp_manager).spawn_background_refresh_all(refresh_interval);
        debug!("Started background refresh for all MCP servers (every 10 minutes)");
    }

    let worker_stats = app_context.worker_registry.stats();
    info!(
        "Workers initialized: {} total, {} healthy",
        worker_stats.total_workers, worker_stats.healthy_workers
    );

    let router_manager = RouterManager::from_config(&config, &app_context).await?;
    let router: Arc<dyn RouterTrait> = router_manager.clone();

    if !config.router_config.health_check.disable_health_check {
        let _health_checker = app_context
            .worker_registry
            .start_health_checker(config.router_config.health_check.check_interval_secs);
        debug!(
            "Started health checker for workers with {}s interval",
            config.router_config.health_check.check_interval_secs
        );
    } else {
        info!("Global health checks disabled via CLI/config; skipping health checker");
    }

    if let Some(ref load_monitor) = app_context.load_monitor {
        load_monitor.start().await;
        debug!("Started LoadMonitor for PowerOfTwo policies");
    }

    let (limiter, processor) = middleware::ConcurrencyLimiter::new(
        app_context.rate_limiter.clone(),
        config.router_config.queue_size,
        Duration::from_secs(config.router_config.queue_timeout_secs),
    );

    match &app_context.rate_limiter {
        None => info!("Rate limiting is disabled (max_concurrent_requests = -1)"),
        Some(bucket) => Metrics::set_admission_state(bucket.capacity(), bucket.in_flight()),
    }

    let router_config = &config.router_config;
    if router_config.reject_video {
        info!("Video input is refused with 400 (reject_video)");
    }
    if router_config.max_images_per_request > 0 {
        info!(
            "Per-request image limit enabled (max_images_per_request = {})",
            router_config.max_images_per_request
        );
    }
    if router_config.max_inflight_images > 0 {
        info!(
            "Image admission limit enabled (max_inflight_images = {})",
            router_config.max_inflight_images
        );
    }
    if router_config.max_inflight_megapixels > 0 {
        info!(
            "Image area limit enabled (max_inflight_megapixels = {}, unmeasured images charged {:.1} MP)",
            router_config.max_inflight_megapixels,
            router_config.unmeasured_image_pixels() as f64 / 1e6
        );
    }
    // Occupancy is published on every reserve and release; seeding it here
    // makes an idle router report 0 rather than nothing.
    Metrics::set_image_limits(
        router_config.max_inflight_images,
        router_config
            .max_inflight_megapixels
            .saturating_mul(1_000_000),
    );
    Metrics::set_image_inflight(IMAGE_INFLIGHT.load(Ordering::Acquire));
    Metrics::set_image_pixels_inflight(IMAGE_PIXELS_INFLIGHT.load(Ordering::Acquire));

    match processor {
        Some(proc) => {
            spawn(proc.run());
            debug!(
                "Started request queue (size: {}, timeout: {}s)",
                config.router_config.queue_size, config.router_config.queue_timeout_secs
            );
        }
        None => {
            debug!(
                "Rate limiting enabled (max_concurrent_requests = {}, queue disabled)",
                config.router_config.max_concurrent_requests
            );
        }
    }

    // Set mesh sync manager to worker registry and policy registry if mesh is enabled
    // This allows these components to sync state across mesh nodes when mesh is enabled,
    // but they work independently without mesh when mesh is disabled.
    // Using thread-safe set_mesh_sync method that works with Arc-wrapped registries
    if let Some(ref sync_manager) = mesh_sync_manager {
        app_context
            .worker_registry
            .set_mesh_sync(Some(sync_manager.clone()));
        info!("Mesh sync manager set on worker registry");

        app_context
            .policy_registry
            .set_mesh_sync(Some(sync_manager.clone()));
        info!("Mesh sync manager set on policy registry");
    }

    // Get mesh cluster state and port before moving mesh_handler into app_state
    let mesh_cluster_state = mesh_handler.as_ref().map(|h| h.state.clone());
    let mesh_port = config
        .mesh_server_config
        .as_ref()
        .map(|c| c.self_addr.port());

    let app_state = Arc::new(AppState {
        router,
        context: app_context.clone(),
        concurrency_queue_tx: limiter.queue_tx.clone(),
        router_manager: Some(router_manager),
        mesh_handler,
        mesh_sync_manager,
    });
    if let Some(service_discovery_config) = config.service_discovery_config {
        if service_discovery_config.enabled {
            let app_context_arc = Arc::clone(&app_state.context);

            match start_service_discovery(
                service_discovery_config,
                app_context_arc,
                mesh_cluster_state,
                mesh_port,
            )
            .await
            {
                Ok(handle) => {
                    info!("Service discovery started");
                    spawn(async move {
                        if let Err(e) = handle.await {
                            error!("Service discovery task failed: {:?}", e);
                        }
                    });
                }
                Err(e) => {
                    error!("Failed to start service discovery: {e:#}");
                    warn!("Continuing without service discovery");
                }
            }
        }
    }

    info!(
        "Router ready | workers: {:?}",
        WorkerManager::get_worker_urls(&app_state.context.worker_registry)
    );

    let request_id_headers = config.request_id_headers.clone().unwrap_or_else(|| {
        vec![
            "x-request-id".to_string(),
            "x-correlation-id".to_string(),
            "x-trace-id".to_string(),
            "request-id".to_string(),
        ]
    });

    let auth_config = AuthConfig {
        api_key: config.router_config.api_key.clone(),
    };

    // Initialize control plane authentication if configured
    let control_plane_auth_state =
        crate::auth::ControlPlaneAuthState::try_init(config.control_plane_auth.as_ref()).await;

    let app = build_app(
        app_state,
        auth_config,
        control_plane_auth_state,
        config.max_payload_size,
        request_id_headers,
        config.router_config.cors_allowed_origins.clone(),
    );

    // TcpListener::bind accepts &str and handles IPv4/IPv6 via ToSocketAddrs
    let bind_addr = format!("{}:{}", config.host, config.port);
    info!("Starting server on {}", bind_addr);

    // Parse address and set up graceful shutdown (common to both TLS and non-TLS)
    let addr: std::net::SocketAddr = bind_addr
        .parse()
        .map_err(|e| format!("Invalid address: {}", e))?;

    let handle = axum_server::Handle::new();
    let handle_clone = handle.clone();
    let grace_period = Duration::from_secs(config.shutdown_grace_period_secs);
    spawn(async move {
        shutdown_signal().await;
        handle_clone.graceful_shutdown(Some(grace_period));
    });

    if config.http2_max_concurrent_streams == 0 {
        return Err("http2_max_concurrent_streams must be greater than 0: 0 advertises SETTINGS_MAX_CONCURRENT_STREAMS=0, which refuses every HTTP/2 stream".into());
    }
    info!(
        "HTTP/2 max_concurrent_streams = {} (per h2 connection); set this at or above the gateway's inference concurrency, or the single h2 connection to the router queues requests above the cap",
        config.http2_max_concurrent_streams
    );

    if let (Some(cert), Some(key)) = (
        &config.router_config.server_cert,
        &config.router_config.server_key,
    ) {
        info!("TLS enabled");
        let tls_config = tls_config(cert, key).await?;

        let mut server = axum_server::bind_rustls(addr, tls_config);
        apply_http2_limits(&mut server, config.http2_max_concurrent_streams);
        server
            .handle(handle)
            .serve(app.into_make_service())
            .await
            .map_err(|e| Box::new(e) as Box<dyn std::error::Error>)?;
    } else {
        let mut server = axum_server::bind(addr);
        apply_http2_limits(&mut server, config.http2_max_concurrent_streams);
        server
            .handle(handle)
            .serve(app.into_make_service())
            .await
            .map_err(|e| Box::new(e) as Box<dyn std::error::Error>)?;
    }

    // HA handler shutdown is handled by the signal in mesh_run! macro
    // No need to manually shutdown here

    Ok(())
}

pub(crate) async fn tls_config(
    cert: &[u8],
    key: &[u8],
) -> Result<axum_server::tls_rustls::RustlsConfig, String> {
    install_crypto_provider();
    axum_server::tls_rustls::RustlsConfig::from_pem(cert.to_vec(), key.to_vec())
        .await
        .map_err(|e| format!("Failed to create TLS config: {}", e))
}

async fn shutdown_signal() {
    let ctrl_c = async {
        signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        signal::unix::signal(signal::unix::SignalKind::terminate())
            .expect("failed to install signal handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {
            info!("Received Ctrl+C, starting graceful shutdown");
        },
        _ = terminate => {
            info!("Received terminate signal, starting graceful shutdown");
        },
    }
}

fn create_cors_layer(allowed_origins: Vec<String>) -> tower_http::cors::CorsLayer {
    use tower_http::cors::Any;

    let cors = if allowed_origins.is_empty() {
        tower_http::cors::CorsLayer::new()
            .allow_origin(Any)
            .allow_methods(Any)
            .allow_headers(Any)
            .expose_headers(Any)
    } else {
        let origins: Vec<http::HeaderValue> = allowed_origins
            .into_iter()
            .filter_map(|origin| origin.parse().ok())
            .collect();

        tower_http::cors::CorsLayer::new()
            .allow_origin(origins)
            .allow_methods([http::Method::GET, http::Method::POST, http::Method::OPTIONS])
            .allow_headers([http::header::CONTENT_TYPE, http::header::AUTHORIZATION])
            .expose_headers([http::header::HeaderName::from_static("x-request-id")])
    };

    cors.max_age(Duration::from_secs(3600))
}

#[cfg(test)]
mod image_admission_tests {
    use super::*;

    /// Reserve count-only slots and return the guard that releases them.
    ///
    /// `try_reserve` is now the bare CAS and builds no guard, so these tests
    /// assemble the count half the way `admit_images` does. `pixels: 0` makes
    /// the area half inert -- `ImageSlotGuard::drop` skips a zero.
    fn reserve_slots(
        counter: &'static AtomicI64,
        images: i64,
        limit: i64,
    ) -> Result<ImageSlotGuard, i64> {
        try_reserve(counter, images, limit).map(|total| {
            Metrics::set_image_inflight(total);
            ImageSlotGuard {
                counter,
                images,
                pixel_counter: &IMAGE_PIXELS_INFLIGHT,
                pixels: 0,
            }
        })
    }

    #[test]
    fn slots_are_reserved_and_released_on_drop() {
        static COUNTER: AtomicI64 = AtomicI64::new(0);

        let first = reserve_slots(&COUNTER, 3, 4).unwrap();
        assert_eq!(COUNTER.load(Ordering::Acquire), 3);

        // One slot left: two do not fit, and the refusal reports what is free
        // without consuming anything.
        assert_eq!(reserve_slots(&COUNTER, 2, 4).unwrap_err(), 1);
        assert_eq!(COUNTER.load(Ordering::Acquire), 3);

        let second = reserve_slots(&COUNTER, 1, 4).unwrap();
        assert_eq!(COUNTER.load(Ordering::Acquire), 4);
        assert_eq!(reserve_slots(&COUNTER, 1, 4).unwrap_err(), 0);

        drop(first);
        assert_eq!(COUNTER.load(Ordering::Acquire), 1);
        drop(second);
        assert_eq!(COUNTER.load(Ordering::Acquire), 0);
    }

    #[test]
    fn a_request_larger_than_the_ceiling_never_fits() {
        static COUNTER: AtomicI64 = AtomicI64::new(0);

        assert_eq!(reserve_slots(&COUNTER, 3, 2).unwrap_err(), 2);
        assert_eq!(COUNTER.load(Ordering::Acquire), 0);
    }

    #[test]
    fn admission_is_a_no_op_when_disabled_or_without_images() {
        let disabled = RouterConfig {
            max_inflight_images: 0,
            ..RouterConfig::default()
        };
        assert!(admit_images(&disabled, 5, 0, "chat").unwrap().is_none());

        let enabled = RouterConfig {
            max_inflight_images: 2,
            ..RouterConfig::default()
        };
        assert!(admit_images(&enabled, 0, 0, "chat").unwrap().is_none());
    }

    #[tokio::test]
    async fn refusal_is_a_429_with_the_shared_error_shape() {
        static COUNTER: AtomicI64 = AtomicI64::new(0);

        // Fill the ceiling through the same reservation path the handlers use.
        let _held = reserve_slots(&COUNTER, 3, 4).unwrap();
        let free = reserve_slots(&COUNTER, 2, 4).unwrap_err();
        assert_eq!(free, 1);

        let rejected = ImageCapacityExceeded::Count {
            images: 2,
            free,
            limit: 4,
        }
        .into_response();
        assert_eq!(rejected.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            rejected
                .headers()
                .get(crate::routers::error::HEADER_X_SMG_ERROR_CODE)
                .unwrap(),
            "image_capacity_exceeded"
        );
        assert_eq!(
            rejected.headers().get(http::header::RETRY_AFTER).unwrap(),
            "2"
        );

        let body = http_body_util::BodyExt::collect(rejected.into_body())
            .await
            .unwrap()
            .to_bytes();
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["code"], "image_capacity_exceeded");
        assert_eq!(
            body["error"]["message"],
            "request carries 2 image(s) but only 1 of 4 image slots are free on this endpoint; retry shortly"
        );
    }

    #[tokio::test]
    async fn slots_are_held_until_the_body_is_consumed() {
        static COUNTER: AtomicI64 = AtomicI64::new(0);

        let guard = reserve_slots(&COUNTER, 2, 8).unwrap();
        let response =
            hold_image_slots(Response::new(axum::body::Body::from("hello")), Some(guard));
        // Returning the response is not the end of the request for a stream.
        assert_eq!(COUNTER.load(Ordering::Acquire), 2);

        let bytes = http_body_util::BodyExt::collect(response.into_body())
            .await
            .unwrap()
            .to_bytes();
        assert_eq!(&bytes[..], b"hello");
        assert_eq!(COUNTER.load(Ordering::Acquire), 0);
    }

    #[test]
    fn slots_are_released_when_the_body_is_dropped_unread() {
        static COUNTER: AtomicI64 = AtomicI64::new(0);

        let guard = reserve_slots(&COUNTER, 2, 8).unwrap();
        let response =
            hold_image_slots(Response::new(axum::body::Body::from("hello")), Some(guard));
        assert_eq!(COUNTER.load(Ordering::Acquire), 2);
        drop(response);
        assert_eq!(COUNTER.load(Ordering::Acquire), 0);
    }
}


#[cfg(test)]
mod http2_limit_tests {
    use std::{
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        },
        time::Duration,
    };

    use axum::{http::Request, routing::get, Router};
    use tokio::net::TcpStream;

    // Drives the production `apply_http2_limits` helper (the one both bind
    // paths call) on a real socket and confirms a single h2 connection runs at
    // most the configured number of handlers at once. If the helper stopped
    // calling `max_concurrent_streams`, the server would advertise hyper's
    // default of 200 and this test would observe 9 concurrent handlers.
    #[tokio::test]
    async fn apply_http2_limits_caps_concurrent_streams_on_the_bind_path() {
        const CAP: u32 = 3;
        const OFFERED: usize = 9;

        let inflight = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let inflight_h = inflight.clone();
        let peak_h = peak.clone();
        let app = Router::new().route(
            "/",
            get(move || {
                let inflight = inflight_h.clone();
                let peak = peak_h.clone();
                async move {
                    let now = inflight.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(now, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(300)).await;
                    inflight.fetch_sub(1, Ordering::SeqCst);
                    "ok"
                }
            }),
        );

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let serve = tokio::spawn(async move {
            let mut server = axum_server::from_tcp(listener).unwrap();
            super::apply_http2_limits(&mut server, CAP);
            server.serve(app.into_make_service()).await
        });
        tokio::time::sleep(Duration::from_millis(300)).await;

        let tcp = TcpStream::connect(addr).await.unwrap();
        let (mut send_request, connection) = h2::client::handshake(tcp).await.unwrap();
        tokio::spawn(async move {
            let _ = connection.await;
        });

        // Warm up one request so the client applies the server's SETTINGS
        // before the concurrency check opens streams.
        {
            let sr = send_request.ready().await.unwrap();
            send_request = sr;
            let req = Request::builder().uri("/").body(()).unwrap();
            let (resp, _s) = send_request.send_request(req, true).unwrap();
            resp.await.unwrap();
        }

        // ready() gates on the peer's advertised cap, so the client never opens
        // more than CAP streams at once; responses finish in the background
        // while each handler holds its stream open.
        let mut handles = Vec::new();
        for _ in 0..OFFERED {
            let sr = send_request.ready().await.unwrap();
            send_request = sr;
            let req = Request::builder().uri("/").body(()).unwrap();
            let (resp, _s) = send_request.send_request(req, true).unwrap();
            handles.push(tokio::spawn(async move {
                let _ = resp.await;
            }));
        }
        let joined = tokio::time::timeout(Duration::from_secs(10), async {
            for h in handles {
                let _ = h.await;
            }
        })
        .await;
        serve.abort();
        assert!(joined.is_ok(), "the h2 client interaction did not finish within 10s");

        let observed = peak.load(Ordering::SeqCst);
        // The cap is the upper bound and is what regresses if the helper stops
        // setting it: without the cap the client opens all OFFERED streams and
        // `observed` reaches OFFERED. The lower bound guards against a
        // trivially-passing run that never exercised concurrency.
        assert!(
            observed <= CAP as usize,
            "the bind-path helper must cap the single h2 connection at {CAP} concurrent handlers, saw {observed}"
        );
        assert!(
            observed >= 2,
            "expected the test to drive concurrent streams, but only saw {observed}"
        );
    }
}
