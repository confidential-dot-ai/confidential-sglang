//! Retry mechanism integration tests
//!
//! Tests for retry behavior: exponential backoff, max retries, and retry-on-failure scenarios.

use axum::{
    body::Body,
    extract::Request,
    http::{header::CONTENT_TYPE, StatusCode},
};
use serde_json::json;
use smg::config::{CircuitBreakerConfig, RetryConfig, RouterConfig};
use tower::ServiceExt;

use crate::common::{
    mock_worker::set_fail_status_code, AppTestContext, TestRouterConfig, TestWorkerConfig,
};

#[cfg(test)]
mod retry_tests {
    use super::*;

    /// Test that retries succeed when at least one worker is healthy
    #[tokio::test]
    async fn test_retry_succeeds_with_healthy_fallback() {
        let retry_config = RetryConfig {
            max_retries: 3,
            initial_backoff_ms: 10,
            max_backoff_ms: 100,
            ..Default::default()
        };
        let config = TestRouterConfig::round_robin_with_retry(3300, retry_config);

        // Model the first worker as down: an unreachable upstream answers 502,
        // a transport fault the router retries on another worker. (An answered
        // 500 is the worker's own per-request error and is not retried across
        // workers, so it would reach the client unchanged.)
        set_fail_status_code(19200, 502);
        let ctx = AppTestContext::new_with_config(
            config,
            vec![
                TestWorkerConfig::flaky(19200, 1.0), // First worker is down (502)
                TestWorkerConfig::healthy(19201),    // Second worker always succeeds
            ],
        )
        .await;

        let app = ctx.create_app().await;

        // Request should succeed via retry to healthy worker
        let payload = json!({
            "text": "Test retry to healthy worker",
            "stream": false
        });

        let req = Request::builder()
            .method("POST")
            .uri("/generate")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_string(&payload).unwrap()))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "Request should succeed via retry"
        );

        ctx.shutdown().await;
    }

    /// Test that retries are disabled when configured
    #[tokio::test]
    async fn test_retries_disabled() {
        let config = RouterConfig::builder()
            .regular_mode(vec![])
            .round_robin_policy()
            .host("127.0.0.1")
            .port(3301)
            .max_payload_size(256 * 1024 * 1024)
            .request_timeout_secs(600)
            .worker_startup_timeout_secs(5)
            .worker_startup_check_interval_secs(1)
            .max_concurrent_requests(64)
            .queue_timeout_secs(60)
            .disable_retries()
            .build_unchecked();

        let ctx = AppTestContext::new_with_config(
            config,
            vec![TestWorkerConfig::flaky(19202, 1.0)], // Always fail
        )
        .await;

        let app = ctx.create_app().await;

        // With retries disabled, request should fail immediately
        let payload = json!({
            "text": "Test no retries",
            "stream": false
        });

        let req = Request::builder()
            .method("POST")
            .uri("/generate")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_string(&payload).unwrap()))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::INTERNAL_SERVER_ERROR,
            "Request should fail without retries"
        );

        ctx.shutdown().await;
    }

    /// Test max retries limit
    #[tokio::test]
    async fn test_max_retries_limit() {
        let retry_config = RetryConfig {
            max_retries: 2,
            initial_backoff_ms: 10,
            max_backoff_ms: 50,
            ..Default::default()
        };
        let config = TestRouterConfig::round_robin_with_retry(3302, retry_config);

        // A down worker answers 502 (transport fault), which the router retries
        // until the budget is exhausted; an answered 500 would not be retried.
        set_fail_status_code(19203, 502);
        let ctx = AppTestContext::new_with_config(
            config,
            vec![TestWorkerConfig::flaky(19203, 1.0)], // Always down (502)
        )
        .await;

        let app = ctx.create_app().await;

        // All retries will fail, should return error after exhausting retries
        let payload = json!({
            "text": "Test max retries",
            "stream": false
        });

        let start = std::time::Instant::now();
        let req = Request::builder()
            .method("POST")
            .uri("/generate")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_string(&payload).unwrap()))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        let elapsed = start.elapsed();

        // An always-502 worker is retried on each attempt and, with no healthy
        // peer, the last 502 reaches the client after the retries are spent.
        assert_eq!(
            resp.status(),
            StatusCode::BAD_GATEWAY,
            "Should fail with the worker's 502 after exhausting retries, got {}",
            resp.status()
        );

        // Should take some time due to backoff (at least initial_backoff_ms)
        // With 2 retries and 10ms initial backoff, should take at least 10ms
        // But don't make this too strict as timing can vary
        assert!(
            elapsed.as_millis() >= 5,
            "Should have some backoff delay, got {}ms",
            elapsed.as_millis()
        );

        ctx.shutdown().await;
    }

    /// Test retry with multiple workers - should eventually find healthy one
    #[tokio::test]
    async fn test_retry_finds_healthy_worker() {
        let retry_config = RetryConfig {
            max_retries: 5,
            initial_backoff_ms: 5,
            max_backoff_ms: 50,
            ..Default::default()
        };
        let config = TestRouterConfig::round_robin_with_retry(3303, retry_config);

        // The two failing workers are down (502, a transport fault), so a
        // request that lands on one is retried onto the healthy worker. An
        // answered 500 would not be retried across workers.
        set_fail_status_code(19204, 502);
        set_fail_status_code(19205, 502);
        let ctx = AppTestContext::new_with_config(
            config,
            vec![
                TestWorkerConfig::flaky(19204, 1.0), // Down (502)
                TestWorkerConfig::flaky(19205, 1.0), // Down (502)
                TestWorkerConfig::healthy(19206),    // Succeed
            ],
        )
        .await;

        let app = ctx.create_app().await;

        // With round robin and retries, should eventually hit the healthy worker
        let payload = json!({
            "text": "Test find healthy worker",
            "stream": false
        });

        let req = Request::builder()
            .method("POST")
            .uri("/generate")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_string(&payload).unwrap()))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "Should succeed by retrying until finding healthy worker"
        );

        ctx.shutdown().await;
    }

    /// An answered 500 is the worker's own per-request error: it is returned
    /// to the client verbatim (never retried onto another worker), and it
    /// counts against that worker's breaker, so a worker that answers 500 to
    /// every request is ejected and its healthy peer then serves everyone.
    #[tokio::test]
    async fn an_answered_500_is_not_retried_and_ejects_the_worker() {
        let retry_config = RetryConfig {
            max_retries: 3,
            initial_backoff_ms: 10,
            max_backoff_ms: 50,
            ..Default::default()
        };
        let config = TestRouterConfig::round_robin_with_reliability(
            3310,
            retry_config,
            CircuitBreakerConfig {
                failure_threshold: 2,
                success_threshold: 1,
                timeout_duration_secs: 60,
                window_duration_secs: 10,
            },
        );
        // The flaky worker answers a real 500 (the default fail status, NOT a
        // transport 502): the contract is that an answered 500 is returned as
        // is and not retried across workers.
        let ctx = AppTestContext::new_with_config(
            config,
            vec![
                TestWorkerConfig::flaky(19210, 1.0), // answers 500 to everything
                TestWorkerConfig::healthy(19211),    // always succeeds
            ],
        )
        .await;

        let app = ctx.create_app().await;
        let mut statuses = Vec::new();
        for i in 0..8 {
            let payload = json!({"text": format!("answered 500 test {}", i), "stream": false});
            let req = Request::builder()
                .method("POST")
                .uri("/generate")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_string(&payload).unwrap()))
                .unwrap();
            statuses.push(app.clone().oneshot(req).await.unwrap().status());
        }

        // At least one request got the worker's 500 verbatim: if the router
        // had retried the answered 500 onto the healthy peer, every request
        // would be 200.
        assert!(
            statuses
                .iter()
                .any(|s| *s == StatusCode::INTERNAL_SERVER_ERROR),
            "an answered 500 must reach the client, not be retried: {statuses:?}"
        );
        // After two failures the flaky worker's breaker opens and it is
        // ejected, so the healthy peer serves the rest: the last requests are
        // all 200.
        assert!(
            statuses[statuses.len() - 3..]
                .iter()
                .all(|s| *s == StatusCode::OK),
            "the healthy peer must serve once the failing worker is ejected: {statuses:?}"
        );

        ctx.shutdown().await;
    }

    /// An answered 503 is backpressure: it is returned to the client verbatim
    /// (not retried onto another worker), and it does NOT count against the
    /// worker's breaker, so the worker is never ejected and keeps taking its
    /// share of traffic.
    #[tokio::test]
    async fn an_answered_503_is_backpressure_not_a_fault_and_not_retried() {
        let retry_config = RetryConfig {
            max_retries: 3,
            initial_backoff_ms: 10,
            max_backoff_ms: 50,
            ..Default::default()
        };
        let config = TestRouterConfig::round_robin_with_reliability(
            3311,
            retry_config,
            CircuitBreakerConfig {
                failure_threshold: 2,
                success_threshold: 1,
                timeout_duration_secs: 60,
                window_duration_secs: 10,
            },
        );
        // One worker answers 503 (backpressure) to every request.
        set_fail_status_code(19220, 503);
        let ctx = AppTestContext::new_with_config(
            config,
            vec![
                TestWorkerConfig::flaky(19220, 1.0), // answers 503 to everything
                TestWorkerConfig::healthy(19221),    // always succeeds
            ],
        )
        .await;

        let app = ctx.create_app().await;
        let mut n_503 = 0;
        let mut n_200 = 0;
        for i in 0..8 {
            let payload = json!({"text": format!("backpressure test {}", i), "stream": false});
            let req = Request::builder()
                .method("POST")
                .uri("/generate")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_string(&payload).unwrap()))
                .unwrap();
            match app.clone().oneshot(req).await.unwrap().status() {
                StatusCode::SERVICE_UNAVAILABLE => n_503 += 1,
                StatusCode::OK => n_200 += 1,
                other => panic!("unexpected status {other}"),
            }
        }

        // The 503s reach the client verbatim (not retried onto the healthy
        // peer, else they would be 200), and they keep coming: 503 is not a
        // fault, so the worker's breaker never opens and it is never ejected,
        // so it keeps taking its round-robin share across the whole run.
        assert!(
            n_503 >= 3,
            "503 is returned verbatim and the worker is not ejected: {n_503}"
        );
        assert!(
            n_200 >= 3,
            "the healthy peer still serves its share: {n_200}"
        );

        ctx.shutdown().await;
    }
}
