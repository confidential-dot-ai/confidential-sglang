//! A prefill/decode pair with only one side up can't answer a request

#[cfg(test)]
mod half_started_pair_tests {
    use std::sync::Arc;

    use axum::{body::Body, extract::Request, http::StatusCode};
    use smg::{
        config::RouterConfig,
        core::{BasicWorkerBuilder, WorkerType},
        routers::{router_manager::RouterManager, RouterTrait},
    };
    use tower::ServiceExt;

    use crate::common::{create_test_context, test_app::create_test_app_with_context};

    #[tokio::test]
    async fn test_health_generate_needs_a_prefill_and_a_decode() {
        let config = RouterConfig::builder()
            .prefill_decode_mode(
                vec![("http://prefill:8000".to_string(), None)],
                vec!["http://decode:8000".to_string()],
            )
            .round_robin_policy()
            .max_concurrent_requests(64)
            .build_unchecked();
        let context = create_test_context(config).await;
        // The router that the server really runs with.
        let router: Arc<dyn RouterTrait> =
            Arc::new(RouterManager::new(context.worker_registry.clone()));
        let app = create_test_app_with_context(router, context.clone());
        let status = |path: &'static str| {
            let app = app.clone();
            async move {
                let request = Request::get(path).body(Body::empty()).unwrap();
                app.oneshot(request).await.unwrap().status()
            }
        };

        for (url, worker_type, expected) in [
            (
                "http://prefill:8000",
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
                StatusCode::SERVICE_UNAVAILABLE,
            ),
            ("http://decode:8000", WorkerType::Decode, StatusCode::OK),
        ] {
            context.worker_registry.register(Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(worker_type)
                    .build(),
            ));
            assert_eq!(status("/readiness").await, expected, "after {url}");
            assert_eq!(status("/health_generate").await, expected, "after {url}");
        }
    }
}
