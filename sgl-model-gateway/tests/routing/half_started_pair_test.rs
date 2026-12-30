//! A prefill/decode pair with only one side up can't answer a request

#[cfg(test)]
mod half_started_pair_tests {
    use std::sync::Arc;

    use axum::{body::Body, extract::Request, http::StatusCode};
    use smg::{
        config::RouterConfig,
        core::{BasicWorkerBuilder, WorkerType},
        routers::{http::pd_router::PD_PAIR_LABEL, router_manager::RouterManager, RouterTrait},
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

        // A regular worker (POST /workers defaults to it) is no use to a PD router.
        context.worker_registry.register(Arc::new(
            BasicWorkerBuilder::new("http://regular:8000")
                .worker_type(WorkerType::Regular)
                .build(),
        ));
        assert_eq!(status("/readiness").await, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(status("/health_generate").await, StatusCode::SERVICE_UNAVAILABLE);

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

    /// Discovered pairs (PD_PAIR_LABEL) under IGW, as --service-discovery runs a
    /// PD router: a prefill of one pair and a decode of another can't serve.
    #[tokio::test]
    async fn test_health_generate_needs_both_sides_of_one_pair_with_discovery() {
        let config = RouterConfig::builder()
            .prefill_decode_mode(vec![], vec![])
            .round_robin_policy()
            .enable_igw()
            .max_concurrent_requests(64)
            .build_unchecked();
        let context = create_test_context(config).await;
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
        let worker = |url: &str, worker_type: WorkerType, pair: &str| {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(worker_type)
                    .label(PD_PAIR_LABEL, pair)
                    .label("model_id", "m")
                    .build(),
            )
        };
        let prefill = WorkerType::Prefill {
            bootstrap_port: None,
        };

        for (url, worker_type, pair, expected) in [
            ("http://a-prefill:8000", prefill.clone(), "a", StatusCode::SERVICE_UNAVAILABLE),
            ("http://b-decode:8000", WorkerType::Decode, "b", StatusCode::SERVICE_UNAVAILABLE),
            ("http://a-decode:8000", WorkerType::Decode, "a", StatusCode::OK),
        ] {
            context.worker_registry.register(worker(url, worker_type, pair));
            assert_eq!(status("/readiness").await, expected, "after {url}");
            assert_eq!(status("/health_generate").await, expected, "after {url}");
        }
    }
}
