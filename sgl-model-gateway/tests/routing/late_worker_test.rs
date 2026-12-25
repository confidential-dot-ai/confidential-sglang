//! A configured worker can take longer to start than the startup timeout

#[cfg(test)]
mod late_worker_tests {
    use std::time::Duration;

    use axum::{
        body::Body,
        extract::Request,
        http::{header::CONTENT_TYPE, StatusCode},
    };
    use serde_json::json;
    use smg::{
        config::{RouterConfig, RouterConfigBuilder},
        core::Job,
        protocols::worker_spec::WorkerConfigRequest,
    };
    use tower::ServiceExt;

    use crate::common::{
        mock_worker::{HealthStatus, MockWorker, MockWorkerConfig, WorkerType},
        AppTestContext,
    };

    const PREFILL: u16 = 19870;
    const DECODE: u16 = 19871;
    const ADDED: u16 = 19872;

    fn worker(port: u16, worker_type: WorkerType) -> MockWorker {
        MockWorker::new(MockWorkerConfig {
            port,
            worker_type,
            health_status: HealthStatus::Healthy,
            response_delay_ms: 0,
            fail_rate: 0.0,
        })
    }

    async fn status(app: &axum::Router, request: Request<Body>) -> StatusCode {
        app.clone().oneshot(request).await.unwrap().status()
    }

    fn readiness() -> Request<Body> {
        Request::get("/readiness").body(Body::empty()).unwrap()
    }

    /// With 1 s the registration tries three times, about 3 s in all.
    async fn start_router(config: RouterConfigBuilder) -> (AppTestContext, axum::Router) {
        let config = config
            .round_robin_policy()
            .worker_startup_timeout_secs(1)
            .worker_startup_check_interval_secs(1)
            .max_concurrent_requests(64)
            .queue_timeout_secs(60)
            .build_unchecked();
        let ctx = AppTestContext::new_with_config(config.clone(), vec![]).await;
        let app = ctx.create_app().await;
        submit(
            &ctx,
            Job::InitializeWorkersFromConfig {
                router_config: Box::new(config),
            },
        )
        .await;
        (ctx, app)
    }

    async fn submit(ctx: &AppTestContext, job: Job) {
        let jobs = ctx.app_context.worker_job_queue.get().unwrap();
        jobs.submit(job).await.unwrap();
    }

    async fn wait_until_ready(app: &axum::Router) {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
        while status(app, readiness()).await != StatusCode::OK {
            assert!(
                tokio::time::Instant::now() < deadline,
                "the router never took its workers"
            );
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }

    #[tokio::test]
    async fn test_pd_router_takes_workers_that_start_after_the_timeout() {
        let (ctx, app) = start_router(RouterConfig::builder().prefill_decode_mode(
            vec![(format!("http://127.0.0.1:{PREFILL}"), None)],
            vec![format!("http://127.0.0.1:{DECODE}")],
        ))
        .await;
        tokio::time::sleep(Duration::from_secs(8)).await;
        assert_eq!(
            status(&app, readiness()).await,
            StatusCode::SERVICE_UNAVAILABLE
        );

        let mut prefill = worker(PREFILL, WorkerType::Prefill);
        let mut decode = worker(DECODE, WorkerType::Decode);
        prefill.start().await.unwrap();
        decode.start().await.unwrap();
        wait_until_ready(&app).await;
        let request = Request::post("/generate")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({"text": "late", "stream": false}).to_string(),
            ))
            .unwrap();
        assert_eq!(status(&app, request).await, StatusCode::OK);

        prefill.stop().await;
        decode.stop().await;
        ctx.shutdown().await;
    }

    #[tokio::test]
    async fn test_a_worker_that_the_api_adds_keeps_the_timeout() {
        let url = format!("http://127.0.0.1:{ADDED}");
        let (ctx, _app) = start_router(RouterConfig::builder().regular_mode(vec![])).await;
        let config: WorkerConfigRequest = serde_json::from_value(json!({"url": url})).unwrap();
        submit(
            &ctx,
            Job::AddWorker {
                config: Box::new(config),
                from_router_config: false,
            },
        )
        .await;

        tokio::time::sleep(Duration::from_secs(8)).await;
        let jobs = ctx.app_context.worker_job_queue.get().unwrap();
        assert_eq!(jobs.get_status(&url).unwrap().status, "failed");
        ctx.shutdown().await;
    }
}
