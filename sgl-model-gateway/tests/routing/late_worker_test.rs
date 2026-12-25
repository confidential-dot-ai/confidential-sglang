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
    use smg::{config::RouterConfig, core::Job};
    use tower::ServiceExt;

    use crate::common::{
        mock_worker::{HealthStatus, MockWorker, MockWorkerConfig, WorkerType},
        AppTestContext,
    };

    const PREFILL: u16 = 19870;
    const DECODE: u16 = 19871;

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

    #[tokio::test]
    async fn test_pd_router_takes_workers_that_start_after_the_timeout() {
        // With 1 s the registration tries three times, about 3 s in all.
        let config = RouterConfig::builder()
            .prefill_decode_mode(
                vec![(format!("http://127.0.0.1:{PREFILL}"), None)],
                vec![format!("http://127.0.0.1:{DECODE}")],
            )
            .round_robin_policy()
            .host("127.0.0.1")
            .port(3870)
            .max_payload_size(1024 * 1024)
            .request_timeout_secs(60)
            .worker_startup_timeout_secs(1)
            .worker_startup_check_interval_secs(1)
            .max_concurrent_requests(64)
            .queue_timeout_secs(60)
            .build_unchecked();
        let ctx = AppTestContext::new_with_config(config.clone(), vec![]).await;
        let app = ctx.create_app().await;
        let jobs = ctx.app_context.worker_job_queue.get().unwrap();
        jobs.submit(Job::InitializeWorkersFromConfig {
            router_config: Box::new(config),
        })
        .await
        .unwrap();

        tokio::time::sleep(Duration::from_secs(8)).await;
        assert_eq!(
            status(&app, readiness()).await,
            StatusCode::SERVICE_UNAVAILABLE
        );

        let mut prefill = worker(PREFILL, WorkerType::Prefill);
        let mut decode = worker(DECODE, WorkerType::Decode);
        prefill.start().await.unwrap();
        decode.start().await.unwrap();

        let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
        while status(&app, readiness()).await != StatusCode::OK {
            assert!(
                tokio::time::Instant::now() < deadline,
                "the router never took its workers"
            );
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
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
}
