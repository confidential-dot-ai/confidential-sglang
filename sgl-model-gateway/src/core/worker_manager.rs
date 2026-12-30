//! Worker Management Module
//!
//! Provides worker lifecycle operations and fan-out request utilities.

use std::{collections::HashMap, sync::Arc, time::Duration};

use axum::response::{IntoResponse, Response};
use futures::{
    future,
    stream::{self, StreamExt},
};
use http::StatusCode;
use serde_json::Value;
use tokio::{
    sync::{watch, Mutex},
    task::JoinHandle,
};
use tracing::{debug, info};

use crate::{
    core::{metrics_aggregator::MetricPack, ConnectionMode, Worker, WorkerRegistry, WorkerType},
    observability::metrics::Metrics,
    policies::PolicyRegistry,
    protocols::worker_spec::{FlushCacheResult, WorkerLoadInfo, WorkerLoadsResult},
};

const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_CONCURRENT: usize = 32;

/// Result of a fan-out request to a single worker
struct WorkerResponse {
    url: String,
    result: Result<reqwest::Response, reqwest::Error>,
}

/// Fan out requests to workers in parallel
async fn fan_out(
    workers: &[Arc<dyn Worker>],
    client: &reqwest::Client,
    endpoint: &str,
    method: reqwest::Method,
) -> Vec<WorkerResponse> {
    let futures: Vec<_> = workers
        .iter()
        .map(|worker| {
            let client = client.clone();
            let url = worker.url().to_string();
            let full_url = format!("{}/{}", url, endpoint);
            let api_key = worker.api_key().clone();
            let method = method.clone();

            async move {
                let mut req = client.request(method, &full_url).timeout(REQUEST_TIMEOUT);
                if let Some(key) = api_key {
                    req = req.bearer_auth(key);
                }
                WorkerResponse {
                    url,
                    result: req.send().await,
                }
            }
        })
        .collect();

    stream::iter(futures)
        .buffer_unordered(MAX_CONCURRENT)
        .collect()
        .await
}

pub enum EngineMetricsResult {
    Ok(String),
    Err(String),
}

impl IntoResponse for EngineMetricsResult {
    fn into_response(self) -> Response {
        match self {
            Self::Ok(text) => (StatusCode::OK, text).into_response(),
            Self::Err(msg) => (StatusCode::INTERNAL_SERVER_ERROR, msg).into_response(),
        }
    }
}

pub struct WorkerManager;

impl WorkerManager {
    pub fn get_worker_urls(registry: &Arc<WorkerRegistry>) -> Vec<String> {
        registry
            .get_all()
            .iter()
            .map(|w| w.url().to_string())
            .collect()
    }

    pub async fn flush_cache_all(
        worker_registry: &WorkerRegistry,
        client: &reqwest::Client,
    ) -> FlushCacheResult {
        let workers = worker_registry.get_all();
        let total_workers = workers.len();

        let http_workers: Vec<_> = workers
            .into_iter()
            .filter(|w| matches!(w.connection_mode(), ConnectionMode::Http))
            .collect();

        if http_workers.is_empty() {
            return FlushCacheResult {
                successful: vec![],
                failed: vec![],
                total_workers,
                http_workers: 0,
                message: "No HTTP workers available for cache flush".to_string(),
            };
        }

        info!(
            "Flushing cache on {} HTTP workers (out of {} total)",
            http_workers.len(),
            total_workers
        );

        let responses = fan_out(&http_workers, client, "flush_cache", reqwest::Method::POST).await;

        let mut successful = Vec::new();
        let mut failed = Vec::new();

        for resp in responses {
            match resp.result {
                Ok(r) if r.status().is_success() => successful.push(resp.url),
                Ok(r) => failed.push((resp.url, format!("HTTP {}", r.status()))),
                Err(e) => failed.push((resp.url, e.to_string())),
            }
        }

        let message = if failed.is_empty() {
            format!(
                "Successfully flushed cache on all {} HTTP workers",
                successful.len()
            )
        } else {
            format!(
                "Cache flush: {} succeeded, {} failed",
                successful.len(),
                failed.len()
            )
        };

        info!("{}", message);

        FlushCacheResult {
            successful,
            failed,
            total_workers,
            http_workers: http_workers.len(),
            message,
        }
    }

    pub async fn get_all_worker_loads(
        worker_registry: &WorkerRegistry,
        client: &reqwest::Client,
    ) -> WorkerLoadsResult {
        let workers = worker_registry.get_all();
        let total_workers = workers.len();

        // DP-aware workers share one engine (url() is a virtual `base@rank`),
        // so fetch /v1/loads once per engine and map each rank to its entry.
        let mut engines: HashMap<&str, Vec<&Arc<dyn Worker>>> = HashMap::new();
        let mut loads = Vec::new();
        for worker in &workers {
            if matches!(worker.connection_mode(), ConnectionMode::Http) {
                engines.entry(worker.base_url()).or_default().push(worker);
            } else {
                loads.push(Self::load_info(worker, -1));
            }
        }

        let futures: Vec<_> = engines
            .into_iter()
            .map(|(base_url, workers)| async move {
                let api_key = workers[0].api_key().as_deref();
                let json = Self::fetch_loads(client, base_url, api_key).await;
                workers
                    .into_iter()
                    .map(|worker| {
                        let load = json
                            .as_ref()
                            .and_then(|json| Self::parse_load(json, worker.dp_rank()))
                            .unwrap_or(-1);
                        Self::load_info(worker, load)
                    })
                    .collect::<Vec<_>>()
            })
            .collect();

        loads.extend(future::join_all(futures).await.into_iter().flatten());
        let successful = loads.iter().filter(|l| l.load >= 0).count();
        let failed = loads.iter().filter(|l| l.load < 0).count();

        WorkerLoadsResult {
            loads,
            total_workers,
            successful,
            failed,
        }
    }

    fn load_info(worker: &Arc<dyn Worker>, load: isize) -> WorkerLoadInfo {
        WorkerLoadInfo {
            worker: worker.url().to_string(),
            worker_type: match worker.worker_type() {
                WorkerType::Regular => None,
                WorkerType::Prefill { .. } => Some("prefill".to_string()),
                WorkerType::Decode => Some("decode".to_string()),
            },
            load,
        }
    }

    async fn fetch_loads(
        client: &reqwest::Client,
        base_url: &str,
        api_key: Option<&str>,
    ) -> Option<Value> {
        let load_url = format!("{}/v1/loads?include=core", base_url.trim_end_matches('/'));
        let mut req = client.get(&load_url).timeout(REQUEST_TIMEOUT);
        if let Some(key) = api_key {
            req = req.bearer_auth(key);
        }

        match req.send().await {
            Ok(r) if r.status().is_success() => r.json::<Value>().await.ok(),
            _ => None,
        }
    }

    /// Token load from a `/v1/loads` response: the `loads[]` entry of `dp_rank`,
    /// the sum over `loads[]` for a non-DP worker, or legacy `aggregate.total_tokens`.
    fn parse_load(json: &Value, dp_rank: Option<usize>) -> Option<isize> {
        let tokens = |entry: &Value| entry.get("num_total_tokens").and_then(Value::as_i64);
        let load = match (json.get("loads").and_then(Value::as_array), dp_rank) {
            (Some(entries), Some(rank)) => entries
                .iter()
                .find(|e| e.get("dp_rank").and_then(Value::as_u64) == Some(rank as u64))
                .and_then(tokens),
            (Some(entries), None) => entries.iter().map(tokens).sum(),
            (None, _) => json
                .get("aggregate")
                .and_then(|a| a.get("total_tokens"))
                .and_then(Value::as_i64),
        };
        load.filter(|n| *n >= 0).map(|n| n as isize)
    }

    /// Uncached prompt tokens waiting in this router's prefill workers: the sum of
    /// their `/v1/loads` `num_waiting_uncached_tokens`, with how many answered.
    pub async fn get_prefill_waiting_tokens(
        worker_registry: &WorkerRegistry,
        client: &reqwest::Client,
    ) -> PrefillLoad {
        let mut engines: HashMap<&str, Vec<&Arc<dyn Worker>>> = HashMap::new();
        let workers = worker_registry.get_all();
        for worker in &workers {
            if matches!(worker.worker_type(), WorkerType::Prefill { .. })
                && matches!(worker.connection_mode(), ConnectionMode::Http)
            {
                engines.entry(worker.base_url()).or_default().push(worker);
            }
        }
        let prefills = engines.values().map(Vec::len).sum();
        let futures = engines.into_iter().map(|(base_url, workers)| async move {
            let api_key = workers[0].api_key().as_deref();
            let json = Self::fetch_loads(client, base_url, api_key).await;
            workers
                .into_iter()
                .map(|worker| {
                    json.as_ref()
                        .and_then(|json| Self::parse_waiting_uncached(json, worker.dp_rank()))
                })
                .collect::<Vec<_>>()
        });
        let answers: Vec<Option<i64>> = future::join_all(futures)
            .await
            .into_iter()
            .flatten()
            .collect();
        PrefillLoad {
            waiting_uncached_tokens: answers.iter().flatten().sum(),
            prefills,
            answered: answers.iter().filter(|a| a.is_some()).count(),
        }
    }

    /// `num_waiting_uncached_tokens` from a `/v1/loads` response: the entry of
    /// `dp_rank`, or the sum over `loads[]` for a non-DP worker.
    fn parse_waiting_uncached(json: &Value, dp_rank: Option<usize>) -> Option<i64> {
        let tokens = |entry: &Value| {
            entry
                .get("num_waiting_uncached_tokens")
                .and_then(Value::as_i64)
        };
        let entries = json.get("loads").and_then(Value::as_array)?;
        let load = match dp_rank {
            Some(rank) => entries
                .iter()
                .find(|e| e.get("dp_rank").and_then(Value::as_u64) == Some(rank as u64))
                .and_then(tokens),
            None => entries.iter().map(tokens).sum(),
        };
        load.filter(|n| *n >= 0)
    }

    /// A pd-router's `/v1/prefill_load`: its prefills' waiting uncached tokens, or
    /// None when the router does not answer or not every prefill did.
    async fn fetch_prefill_load(
        client: &reqwest::Client,
        base_url: &str,
        api_key: Option<&str>,
    ) -> Option<isize> {
        let url = format!("{}/v1/prefill_load", base_url.trim_end_matches('/'));
        let mut req = client.get(&url).timeout(REQUEST_TIMEOUT);
        if let Some(key) = api_key {
            req = req.bearer_auth(key);
        }
        let json = match req.send().await {
            Ok(r) if r.status().is_success() => r.json::<Value>().await.ok()?,
            _ => return None,
        };
        Self::parse_prefill_load(&json)
    }

    fn parse_prefill_load(json: &Value) -> Option<isize> {
        let field = |name| json.get(name).and_then(Value::as_i64);
        let (tokens, prefills, answered) = (
            field("waiting_uncached_tokens")?,
            field("prefills")?,
            field("answered")?,
        );
        (prefills > 0 && answered == prefills && tokens >= 0).then_some(tokens as isize)
    }

    pub async fn get_engine_metrics(
        worker_registry: &WorkerRegistry,
        client: &reqwest::Client,
    ) -> EngineMetricsResult {
        let workers = worker_registry.get_all();

        if workers.is_empty() {
            return EngineMetricsResult::Err("No available workers".to_string());
        }

        let responses = fan_out(&workers, client, "metrics", reqwest::Method::GET).await;

        let mut metric_packs = Vec::new();
        for resp in responses {
            if let Ok(r) = resp.result {
                if r.status().is_success() {
                    if let Ok(text) = r.text().await {
                        metric_packs.push(MetricPack {
                            labels: vec![("worker_addr".into(), resp.url)],
                            metrics_text: text,
                        });
                    }
                }
            }
        }

        if metric_packs.is_empty() {
            return EngineMetricsResult::Err("All backend requests failed".to_string());
        }

        match crate::core::metrics_aggregator::aggregate_metrics(metric_packs) {
            Ok(text) => EngineMetricsResult::Ok(text),
            Err(e) => EngineMetricsResult::Err(format!("Failed to aggregate metrics: {}", e)),
        }
    }
}

/// A pd-router's prefill work, served on `/v1/prefill_load`.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct PrefillLoad {
    pub waiting_uncached_tokens: i64,
    pub prefills: usize,
    pub answered: usize,
}

/// Load monitoring service that periodically fetches worker loads
pub struct LoadMonitor {
    worker_registry: Arc<WorkerRegistry>,
    policy_registry: Arc<PolicyRegistry>,
    client: reqwest::Client,
    interval: Duration,
    /// `--prefill-load-poll-ms`: how often to read each worker's prefill work.
    prefill_poll: Option<Duration>,
    /// `--prefill-cost-routing`: policies route cache hits by prefill work too.
    prefill_cost_routing: bool,
    tx: watch::Sender<HashMap<String, isize>>,
    rx: watch::Receiver<HashMap<String, isize>>,
    monitor_handle: Arc<Mutex<Option<JoinHandle<()>>>>,
    prefill_handle: Arc<Mutex<Option<JoinHandle<()>>>>,
}

impl LoadMonitor {
    pub fn new(
        worker_registry: Arc<WorkerRegistry>,
        policy_registry: Arc<PolicyRegistry>,
        client: reqwest::Client,
        interval_secs: u64,
    ) -> Self {
        let (tx, rx) = watch::channel(HashMap::new());

        Self {
            worker_registry,
            policy_registry,
            client,
            interval: Duration::from_secs(interval_secs),
            prefill_poll: None,
            prefill_cost_routing: false,
            tx,
            rx,
            monitor_handle: Arc::new(Mutex::new(None)),
            prefill_handle: Arc::new(Mutex::new(None)),
        }
    }

    pub fn with_prefill_poll(mut self, poll_ms: Option<u64>, cost_routing: bool) -> Self {
        self.prefill_poll = poll_ms.filter(|ms| *ms > 0).map(Duration::from_millis);
        self.prefill_cost_routing = cost_routing;
        self
    }

    pub async fn start(&self) {
        let mut handle_guard = self.monitor_handle.lock().await;
        if handle_guard.is_some() {
            debug!("Load monitoring already running");
            return;
        }

        info!(
            "Starting load monitoring with interval: {:?}",
            self.interval
        );

        let worker_registry = Arc::clone(&self.worker_registry);
        let policy_registry = Arc::clone(&self.policy_registry);
        let client = self.client.clone();
        let interval = self.interval;
        let tx = self.tx.clone();

        let handle = tokio::spawn(async move {
            Self::monitor_loop(worker_registry, policy_registry, client, interval, tx).await;
        });

        *handle_guard = Some(handle);
        drop(handle_guard);

        if let Some(poll) = self.prefill_poll {
            let mut prefill_guard = self.prefill_handle.lock().await;
            if prefill_guard.is_none() {
                info!("Starting prefill load polling every {:?}", poll);
                let worker_registry = Arc::clone(&self.worker_registry);
                let policy_registry = Arc::clone(&self.policy_registry);
                let client = self.client.clone();
                let cost_routing = self.prefill_cost_routing;
                *prefill_guard = Some(tokio::spawn(async move {
                    Self::prefill_loop(
                        worker_registry,
                        policy_registry,
                        client,
                        poll,
                        cost_routing,
                    )
                    .await;
                }));
            }
        }
    }

    /// Read every worker's `/v1/prefill_load` (the pd-routers behind this
    /// router) and hand the values to the policies; a worker that does not
    /// answer is left out, so policies fall back to request counts for it.
    async fn prefill_loop(
        worker_registry: Arc<WorkerRegistry>,
        policy_registry: Arc<PolicyRegistry>,
        client: reqwest::Client,
        poll: Duration,
        cost_routing: bool,
    ) {
        let mut timer = tokio::time::interval(poll);
        timer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            timer.tick().await;
            let workers = worker_registry.get_all();
            let reads = workers.iter().map(|worker| {
                let client = &client;
                async move {
                    let load = WorkerManager::fetch_prefill_load(
                        client,
                        worker.base_url(),
                        worker.api_key().as_deref(),
                    )
                    .await;
                    (worker.url().to_string(), load)
                }
            });
            let loads: HashMap<String, isize> = future::join_all(reads)
                .await
                .into_iter()
                .filter_map(|(url, load)| load.map(|load| (url, load)))
                .collect();
            for (url, tokens) in &loads {
                Metrics::set_prefill_waiting_uncached_tokens(url, *tokens);
            }
            for policy in policy_registry.get_all_policies() {
                policy.update_prefill_loads(&loads, cost_routing);
            }
        }
    }

    pub async fn stop(&self) {
        let mut handle_guard = self.monitor_handle.lock().await;
        if let Some(handle) = handle_guard.take() {
            info!("Stopping load monitoring");
            handle.abort();
            let _ = handle.await; // Wait for task to finish
        }
        if let Some(handle) = self.prefill_handle.lock().await.take() {
            handle.abort();
            let _ = handle.await;
        }
    }

    pub fn subscribe(&self) -> watch::Receiver<HashMap<String, isize>> {
        self.rx.clone()
    }

    async fn monitor_loop(
        worker_registry: Arc<WorkerRegistry>,
        policy_registry: Arc<PolicyRegistry>,
        client: reqwest::Client,
        interval: Duration,
        tx: watch::Sender<HashMap<String, isize>>,
    ) {
        let mut interval_timer = tokio::time::interval(interval);

        loop {
            interval_timer.tick().await;

            let power_of_two_policies = policy_registry.get_all_power_of_two_policies();

            if power_of_two_policies.is_empty() {
                debug!("No PowerOfTwo policies found, skipping load fetch");
                continue;
            }

            let result = WorkerManager::get_all_worker_loads(&worker_registry, &client).await;

            // Drop failed fetches (-1) so policies fall back to request counts
            let loads: HashMap<String, isize> = result
                .loads
                .into_iter()
                .filter(|l| l.load >= 0)
                .map(|l| (l.worker, l.load))
                .collect();

            debug!(
                "Fetched loads from {} workers, updating {} PowerOfTwo policies",
                loads.len(),
                power_of_two_policies.len()
            );
            // Publish even when empty so stale loads are cleared
            for policy in &power_of_two_policies {
                policy.update_loads(&loads);
            }
            let _ = tx.send(loads);
        }
    }

    pub async fn is_running(&self) -> bool {
        let handle_guard = self.monitor_handle.lock().await;
        handle_guard.is_some()
    }
}

impl Drop for LoadMonitor {
    fn drop(&mut self) {
        if let Ok(mut handle_guard) = self.monitor_handle.try_lock() {
            if let Some(handle) = handle_guard.take() {
                handle.abort();
            }
        }
        if let Ok(mut handle_guard) = self.prefill_handle.try_lock() {
            if let Some(handle) = handle_guard.take() {
                handle.abort();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn test_parse_prefill_work() {
        let json = json!({"loads": [
            {"dp_rank": 0, "num_waiting_uncached_tokens": 300},
            {"dp_rank": 1, "num_waiting_uncached_tokens": 20}
        ]});
        assert_eq!(
            WorkerManager::parse_waiting_uncached(&json, Some(1)),
            Some(20)
        );
        assert_eq!(
            WorkerManager::parse_waiting_uncached(&json, None),
            Some(320)
        );
        assert_eq!(
            WorkerManager::parse_waiting_uncached(&json!({}), None),
            None
        );

        let full = json!({"waiting_uncached_tokens": 9000, "prefills": 2, "answered": 2});
        assert_eq!(WorkerManager::parse_prefill_load(&full), Some(9000));
        // A prefill that did not answer, or no prefills at all: unknown, not zero.
        let partial = json!({"waiting_uncached_tokens": 10, "prefills": 2, "answered": 1});
        assert_eq!(WorkerManager::parse_prefill_load(&partial), None);
        let none = json!({"waiting_uncached_tokens": 0, "prefills": 0, "answered": 0});
        assert_eq!(WorkerManager::parse_prefill_load(&none), None);
    }

    #[test]
    fn test_parse_load() {
        let json = json!({"loads": [
            {"dp_rank": 0, "num_total_tokens": 100},
            {"dp_rank": 1, "num_total_tokens": 20}
        ]});
        assert_eq!(WorkerManager::parse_load(&json, Some(1)), Some(20));
        assert_eq!(WorkerManager::parse_load(&json, Some(2)), None);
        assert_eq!(WorkerManager::parse_load(&json, None), Some(120));

        let legacy = json!({"aggregate": {"total_tokens": 7}});
        assert_eq!(WorkerManager::parse_load(&legacy, None), Some(7));
    }
}
