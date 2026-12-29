use std::{
    collections::{HashMap, HashSet},
    net::{IpAddr, SocketAddr},
    sync::{Arc, Mutex},
    time::Duration,
};

use anyhow::Context;
use futures::{StreamExt, TryStreamExt};
use k8s_openapi::api::core::v1::Pod;
use kube::{
    api::{Api, ListParams},
    runtime::{
        watcher::{watcher, Config},
        WatchStreamExt,
    },
    Client,
};
use smg_mesh::service::{
    gossip::{NodeState, NodeStatus},
    ClusterState,
};
use tokio::{task, time};
use tracing::{debug, error, info, warn};

use crate::{
    app_context::AppContext,
    core::Job,
    observability::metrics::{metrics_labels, Metrics},
    protocols::worker_spec::WorkerConfigRequest,
    routers::http::pd_router::PD_PAIR_LABEL,
};

#[derive(Debug, Clone)]
pub struct ServiceDiscoveryConfig {
    pub enabled: bool,
    pub selector: HashMap<String, String>,
    pub check_interval: Duration,
    pub port: u16,
    pub namespace: Option<String>,
    // PD mode specific configuration
    pub pd_mode: bool,
    pub prefill_selector: HashMap<String, String>,
    pub decode_selector: HashMap<String, String>,
    // Bootstrap port annotation specific to mooncake implementation
    pub bootstrap_port_annotation: String,
    // Router node discovery for mesh
    pub router_selector: HashMap<String, String>,
    pub router_mesh_port_annotation: String,
    // When true (IGW mode), also discover selector pods as Regular workers alongside PD workers
    pub igw_mode: bool,
}

impl Default for ServiceDiscoveryConfig {
    fn default() -> Self {
        ServiceDiscoveryConfig {
            enabled: false,
            selector: HashMap::new(),
            check_interval: Duration::from_secs(60),
            port: 8000,
            namespace: None,
            pd_mode: false,
            prefill_selector: HashMap::new(),
            decode_selector: HashMap::new(),
            bootstrap_port_annotation: "sglang.ai/bootstrap-port".to_string(),
            router_selector: HashMap::new(),
            router_mesh_port_annotation: "sglang.ai/ha-port".to_string(),
            igw_mode: false,
        }
    }
}

impl ServiceDiscoveryConfig {
    pub fn warn_if_misconfigured(&self) {
        if self.pd_mode && !self.igw_mode && !self.selector.is_empty() {
            warn!(
                "--selector is set in PD mode without IGW mode enabled; \
                regular worker discovery alongside PD workers requires IGW mode, \
                selector will be ignored"
            );
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PodType {
    Prefill,
    Decode,
    Regular,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PodInfo {
    pub name: String,
    pub ip: IpAddr,
    pub status: String,
    pub is_ready: bool,
    pub pod_type: Option<PodType>,
    pub bootstrap_port: Option<u16>,
    pub is_router: bool,
    pub mesh_port: Option<u16>,
    /// PD mode, a pod that serves one prefill/decode pair: (prefill port,
    /// decode port) from its PD_PREFILL_PORT_ANNOTATION and
    /// PD_DECODE_PORT_ANNOTATION. Both workers get PD_PAIR_LABEL = pod name.
    pub pair_ports: Option<(u16, u16)>,
}

/// Pod annotations that make one pod a prefill/decode pair (PD mode): the
/// prefill worker's port and the decode worker's port on the pod's IP.
pub const PD_PREFILL_PORT_ANNOTATION: &str = "sglang.ai/prefill-port";
pub const PD_DECODE_PORT_ANNOTATION: &str = "sglang.ai/decode-port";

/// One worker that discovery registers for a pod.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredWorker {
    pub url: String,
    pub worker_type: Option<String>,
    pub bootstrap_port: Option<u16>,
    pub labels: HashMap<String, String>,
}

impl PodInfo {
    fn matches_selector(pod: &Pod, selector: &HashMap<String, String>) -> bool {
        if selector.is_empty() {
            return false;
        }

        pod.metadata
            .labels
            .as_ref()
            .is_some_and(|labels| selector.iter().all(|(k, v)| labels.get(k) == Some(v)))
    }

    pub fn should_include(pod: &Pod, config: &ServiceDiscoveryConfig) -> bool {
        if config.pd_mode {
            if config.prefill_selector.is_empty()
                && config.decode_selector.is_empty()
                && (!config.igw_mode || config.selector.is_empty())
            {
                warn!("PD mode enabled but both prefill_selector and decode_selector are empty");
                return false;
            }
            let matches_pd = Self::matches_selector(pod, &config.prefill_selector)
                || Self::matches_selector(pod, &config.decode_selector);
            // In IGW mode, also discover regular workers via the selector field
            let matches_regular = config.igw_mode
                && !config.selector.is_empty()
                && Self::matches_selector(pod, &config.selector);
            matches_pd || matches_regular
        } else {
            if config.selector.is_empty() {
                warn!("Regular mode enabled but selector is empty");
                return false;
            }
            Self::matches_selector(pod, &config.selector)
        }
    }

    pub fn from_pod(pod: &Pod, config: Option<&ServiceDiscoveryConfig>) -> Option<Self> {
        let name = pod.metadata.name.clone()?;
        let status = pod.status.clone()?;
        let ip = pod_address(&name, &status.pod_ip?)?;

        let is_ready = if let Some(conditions) = &status.conditions {
            conditions
                .iter()
                .any(|condition| condition.type_ == "Ready" && condition.status == "True")
        } else {
            false
        };

        let pod_status = status.phase.unwrap_or_else(|| "Unknown".to_string());

        let pod_type = if let Some(config) = config {
            if config.pd_mode {
                if Self::matches_selector(pod, &config.prefill_selector) {
                    Some(PodType::Prefill)
                } else if Self::matches_selector(pod, &config.decode_selector) {
                    Some(PodType::Decode)
                } else {
                    Some(PodType::Regular)
                }
            } else {
                Some(PodType::Regular)
            }
        } else {
            None
        };

        let bootstrap_port = if matches!(pod_type, Some(PodType::Prefill)) {
            if let Some(config) = config {
                pod.metadata
                    .annotations
                    .as_ref()
                    .and_then(|annotations| annotations.get(&config.bootstrap_port_annotation))
                    .and_then(|port_str| port_str.parse::<u16>().ok())
            } else {
                None
            }
        } else {
            None
        };

        // A pair pod names both of its worker ports. A pod that names only
        // one, or the same port twice, is refused rather than registered as
        // an unpaired worker.
        let pair_ports = match (config, &pod_type) {
            (Some(config), Some(PodType::Prefill | PodType::Decode)) if config.pd_mode => {
                let annotation = |key: &str| {
                    pod.metadata
                        .annotations
                        .as_ref()
                        .and_then(|annotations| annotations.get(key))
                        .map(|value| value.parse::<u16>().ok().filter(|port| *port != 0))
                };
                match (
                    annotation(PD_PREFILL_PORT_ANNOTATION),
                    annotation(PD_DECODE_PORT_ANNOTATION),
                ) {
                    (None, None) => None,
                    (Some(Some(prefill)), Some(Some(decode))) if prefill != decode => {
                        Some((prefill, decode))
                    }
                    _ => {
                        warn!("Pod refused: invalid prefill/decode pair port annotations");
                        return None;
                    }
                }
            }
            _ => None,
        };

        // Check if this is a router pod
        let is_router = if let Some(config) = config {
            !config.router_selector.is_empty()
                && Self::matches_selector(pod, &config.router_selector)
        } else {
            false
        };

        // Extract mesh port from annotation if this is a router pod
        let mesh_port = if is_router {
            if let Some(config) = config {
                pod.metadata
                    .annotations
                    .as_ref()
                    .and_then(|annotations| annotations.get(&config.router_mesh_port_annotation))
                    .and_then(|port_str| port_str.parse::<u16>().ok())
            } else {
                None
            }
        } else {
            None
        };

        Some(PodInfo {
            name,
            ip,
            status: pod_status,
            is_ready,
            pod_type,
            bootstrap_port,
            is_router,
            mesh_port,
            pair_ports,
        })
    }

    pub fn is_healthy(&self) -> bool {
        self.is_ready && self.status == "Running"
    }

    pub fn worker_url(&self, port: u16) -> String {
        // Default to http:// prefix; workflow will detect actual protocol (HTTP vs gRPC)
        format!("http://{}", SocketAddr::new(self.ip, port))
    }

    /// The router mesh address of a router pod.
    pub fn mesh_address(&self, default_port: u16) -> String {
        SocketAddr::new(self.ip, self.mesh_port.unwrap_or(default_port)).to_string()
    }

    /// The workers this pod serves. A pair pod (PD mode, pair_ports) serves a
    /// prefill and a decode worker on its own ports, both labelled with the
    /// pod name so the PD router keeps them together. Any other pod serves
    /// one worker on the discovery port, typed by its selector match.
    pub fn workers(&self, port: u16, pd_mode: bool) -> Vec<DiscoveredWorker> {
        if let (true, Some((prefill_port, decode_port))) = (pd_mode, self.pair_ports) {
            let labels = HashMap::from([(PD_PAIR_LABEL.to_string(), self.name.clone())]);
            return vec![
                DiscoveredWorker {
                    url: self.worker_url(prefill_port),
                    worker_type: Some("prefill".to_string()),
                    bootstrap_port: self.bootstrap_port,
                    labels: labels.clone(),
                },
                DiscoveredWorker {
                    url: self.worker_url(decode_port),
                    worker_type: Some("decode".to_string()),
                    bootstrap_port: None,
                    labels,
                },
            ];
        }
        let (worker_type, bootstrap_port) = if pd_mode {
            match &self.pod_type {
                Some(PodType::Prefill) => (Some("prefill".to_string()), self.bootstrap_port),
                Some(PodType::Decode) => (Some("decode".to_string()), None),
                Some(PodType::Regular) | None => (None, None),
            }
        } else {
            (None, None)
        };
        vec![DiscoveredWorker {
            url: self.worker_url(port),
            worker_type,
            bootstrap_port,
            labels: HashMap::new(),
        }]
    }
}

/// The address of a pod's `podIP`, or None (with a warning) when it is not an
/// IP address or is one no pod can have: the control plane that reports it is
/// not trusted, and the router sends worker requests to it.
fn pod_address(name: &str, pod_ip: &str) -> Option<IpAddr> {
    let Ok(ip) = pod_ip.parse::<IpAddr>().map(|ip| ip.to_canonical()) else {
        let shown: String = pod_ip.chars().take(64).collect();
        warn!("Pod {name} refused: podIP {shown:?} is not an IP address");
        return None;
    };
    let refused = match ip {
        IpAddr::V4(ip) => {
            ip.is_unspecified()
                || ip.is_loopback()
                || ip.is_link_local()
                || ip.is_multicast()
                || ip.is_broadcast()
        }
        IpAddr::V6(ip) => {
            ip.is_unspecified()
                || ip.is_loopback()
                || ip.is_unicast_link_local()
                || ip.is_multicast()
        }
    };
    if refused {
        warn!("Pod {name} refused: podIP {ip} cannot be a pod address");
        return None;
    }
    Some(ip)
}

/// The Kubernetes API server of service discovery and the files that
/// authenticate it and the router.
struct KubeApiConnection {
    server: String,
    tls_server_name: String,
    ca_file: String,
    token_file: String,
}

impl KubeApiConnection {
    fn from_env() -> anyhow::Result<Self> {
        Ok(Self {
            server: required_env("CI_ROUTER_KUBE_API_SERVER")?,
            tls_server_name: required_env("CI_ROUTER_KUBE_TLS_SERVER_NAME")?,
            ca_file: required_env("CI_ROUTER_KUBE_CA_FILE")?,
            token_file: required_env("CI_ROUTER_KUBE_TOKEN_FILE")?,
        })
    }

    // INVARIANT: the client configuration comes from these four values only.
    // Never load a kubeconfig here, nor $KUBECONFIG, ~/.kube/config or the
    // in-cluster defaults: a kubeconfig can name a command that the client
    // runs to get credentials, so whoever could place or name such a file
    // would run code in the router. See confidential/router/README.md.
    fn client_config(self) -> anyhow::Result<kube::Config> {
        let cluster_url: http::Uri = self
            .server
            .parse()
            .with_context(|| format!("CI_ROUTER_KUBE_API_SERVER is not a URL: {}", self.server))?;
        anyhow::ensure!(
            cluster_url.scheme() == Some(&http::uri::Scheme::HTTPS),
            "CI_ROUTER_KUBE_API_SERVER is not an https URL: {}",
            self.server
        );
        let mut config = kube::Config::new(cluster_url);
        config.tls_server_name = Some(self.tls_server_name);
        config.root_cert = Some(read_certificates(&self.ca_file)?);
        // The client re-reads the file about once a minute, so a rotated token takes effect.
        config.auth_info.token_file = Some(self.token_file);
        Ok(config)
    }
}

/// The addresses of the API server at `cluster_url`: its IP, or the addresses
/// its host name resolves to now.
async fn api_server_addresses(cluster_url: &http::Uri) -> anyhow::Result<Vec<IpAddr>> {
    let host = cluster_url
        .host()
        .context("the API server URL has no host")?;
    let host = host.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = host.parse::<IpAddr>() {
        return Ok(vec![ip.to_canonical()]);
    }
    let port = cluster_url.port_u16().unwrap_or(443);
    let addresses = tokio::net::lookup_host((host, port))
        .await
        .with_context(|| format!("cannot resolve the API server host {host}"))?;
    resolved_addresses(host, addresses.map(|address| address.ip()))
}

fn resolved_addresses(
    host: &str,
    addresses: impl Iterator<Item = IpAddr>,
) -> anyhow::Result<Vec<IpAddr>> {
    let addresses: Vec<IpAddr> = addresses.map(|ip| ip.to_canonical()).collect();
    anyhow::ensure!(
        !addresses.is_empty(),
        "the API server host {host} resolves to no address"
    );
    Ok(addresses)
}

/// `cluster_url` with its host replaced by `ip`.
fn pinned_url(cluster_url: &http::Uri, ip: IpAddr) -> anyhow::Result<http::Uri> {
    let port = cluster_url.port_u16().unwrap_or(443);
    let mut parts = cluster_url.clone().into_parts();
    parts.authority = Some(SocketAddr::new(ip, port).to_string().parse()?);
    Ok(http::Uri::from_parts(parts)?)
}

/// `config` pinned to each address its API server host resolves to, and those
/// addresses. The clients dial no other address, so the addresses hold for the
/// life of discovery. Waits `retry` between attempts until the host resolves.
async fn pin_api_server(
    config: kube::Config,
    retry: Duration,
) -> anyhow::Result<(Vec<kube::Config>, Vec<IpAddr>)> {
    let addresses = loop {
        match api_server_addresses(&config.cluster_url).await {
            Ok(addresses) => break addresses,
            Err(err) => {
                error!("Service discovery paused: {err:#}");
                time::sleep(retry).await;
            }
        }
    };
    let configs = addresses
        .iter()
        .map(|ip| {
            let mut pinned = config.clone();
            pinned.cluster_url = pinned_url(&config.cluster_url, *ip)?;
            Ok(pinned)
        })
        .collect::<anyhow::Result<_>>()?;
    Ok((configs, addresses))
}

/// The API server that both watchers use.
struct ApiServer {
    addresses: Vec<IpAddr>,
    /// One client per address, in the same order.
    pods: Vec<Api<Pod>>,
}

impl ApiServer {
    async fn connect(
        config: kube::Config,
        namespace: Option<&str>,
        retry: Duration,
    ) -> anyhow::Result<Self> {
        let (configs, addresses) = pin_api_server(config, retry).await?;
        let pods = configs
            .into_iter()
            .map(|config| {
                let client = Client::try_from(config)?;
                Ok(match namespace {
                    Some(namespace) => Api::namespaced(client, namespace),
                    None => Api::all(client),
                })
            })
            .collect::<anyhow::Result<_>>()?;
        Ok(Self { addresses, pods })
    }

    /// The client of the first address that lists pods, or the first client
    /// when none does, so that the watch reports the failure and retries.
    async fn reachable_pods(&self) -> Api<Pod> {
        const PROBE_TIMEOUT: Duration = Duration::from_secs(10);

        for (ip, pods) in self.addresses.iter().zip(&self.pods) {
            let probe = ListParams::default().limit(1);
            match time::timeout(PROBE_TIMEOUT, pods.list(&probe)).await {
                Ok(Ok(_)) => return pods.clone(),
                Ok(Err(err)) => warn!("Kubernetes API server {ip} cannot list pods: {err}"),
                Err(_) => warn!("Kubernetes API server {ip} does not answer"),
            }
        }
        self.pods[0].clone()
    }
}

/// The pod's discovery info, or None when `PodInfo::from_pod` refuses it or,
/// unless it is being deleted, its address is one of the API server's.
fn discovered_pod(
    pod: &Pod,
    config: &ServiceDiscoveryConfig,
    api_server_addresses: &[IpAddr],
) -> Option<PodInfo> {
    let pod_info = PodInfo::from_pod(pod, Some(config))?;
    // A deletion only withdraws workers; refusing it could leave one behind.
    if pod.metadata.deletion_timestamp.is_none() && api_server_addresses.contains(&pod_info.ip) {
        warn!(
            "Pod {} refused: podIP {} is an address of the Kubernetes API server",
            pod_info.name, pod_info.ip
        );
        return None;
    }
    Some(pod_info)
}

fn required_env(name: &str) -> anyhow::Result<String> {
    std::env::var(name).with_context(|| format!("{name} is not set"))
}

fn read_certificates(pem_file: &str) -> anyhow::Result<Vec<Vec<u8>>> {
    let file = std::fs::File::open(pem_file).with_context(|| format!("cannot open {pem_file}"))?;
    let mut certificates = Vec::new();
    for certificate in rustls_pemfile::certs(&mut std::io::BufReader::new(file)) {
        let der = certificate.with_context(|| format!("cannot read {pem_file}"))?;
        certificates.push(der.to_vec());
    }
    anyhow::ensure!(!certificates.is_empty(), "{pem_file} holds no certificate");
    Ok(certificates)
}

pub async fn start_service_discovery(
    config: ServiceDiscoveryConfig,
    app_context: Arc<AppContext>,
    mesh_cluster_state: Option<ClusterState>,
    mesh_port: Option<u16>,
) -> anyhow::Result<task::JoinHandle<()>> {
    if !config.enabled {
        anyhow::bail!("Service discovery is disabled");
    }

    crate::app_context::install_crypto_provider();

    let client_config = KubeApiConnection::from_env()?.client_config()?;
    // The clients in use are built once the host resolves; report a
    // configuration that cannot build one to the caller now.
    Client::try_from(client_config.clone()).context("cannot build the Kubernetes client")?;

    // Log the appropriate selectors based on mode
    if config.pd_mode {
        let prefill_selector = config
            .prefill_selector
            .iter()
            .map(|(k, v)| format!("{}={}", k, v))
            .collect::<Vec<_>>()
            .join(",");

        let decode_selector = config
            .decode_selector
            .iter()
            .map(|(k, v)| format!("{}={}", k, v))
            .collect::<Vec<_>>()
            .join(",");

        info!(
            "Starting K8s service discovery | PD mode | prefill: '{}' | decode: '{}'",
            prefill_selector, decode_selector
        );
    } else {
        let label_selector = config
            .selector
            .iter()
            .map(|(k, v)| format!("{}={}", k, v))
            .collect::<Vec<_>>()
            .join(",");

        info!(
            "Starting K8s service discovery | selector: '{}'",
            label_selector
        );
    }

    // Log router discovery if enabled
    if !config.router_selector.is_empty() {
        let router_selector = config
            .router_selector
            .iter()
            .map(|(k, v)| format!("{}={}", k, v))
            .collect::<Vec<_>>()
            .join(",");
        info!(
            "Router node discovery enabled | selector: '{}' | mesh port annotation: '{}'",
            router_selector, config.router_mesh_port_annotation
        );
    }

    let handle = task::spawn(async move {
        let api_server = match ApiServer::connect(
            client_config,
            config.namespace.as_deref(),
            config.check_interval,
        )
        .await
        {
            Ok(api_server) => Arc::new(api_server),
            Err(err) => {
                error!("Service discovery stopped: {err:#}");
                return;
            }
        };
        let tracked_pods = Arc::new(Mutex::new(HashSet::new()));

        debug!("K8s service discovery initialized");

        let config_arc = Arc::new(config.clone());
        let port = config.port;

        // Spawn router discovery task if enabled and mesh is available
        // Router discovery requires mesh to be enabled to update cluster state
        // If mesh is not enabled, router discovery is skipped and service discovery works independently
        if !config_arc.router_selector.is_empty() {
            if let (Some(cluster_state), Some(mesh_port)) = (mesh_cluster_state.clone(), mesh_port)
            {
                let router_config = config_arc.clone();
                let router_api_server = Arc::clone(&api_server);
                tokio::spawn(async move {
                    start_router_discovery(
                        router_config,
                        router_api_server,
                        cluster_state,
                        mesh_port,
                    )
                    .await;
                });
                info!("Router discovery enabled (requires mesh to be enabled)");
            } else {
                warn!(
                    "Router selector configured but mesh is not enabled (mesh cluster state or mesh port not provided). \
                    Router discovery requires mesh to be enabled. Skipping router discovery."
                );
            }
        }

        let mut retry_delay = Duration::from_secs(1);
        const MAX_RETRY_DELAY: Duration = Duration::from_secs(300);

        loop {
            let watcher_config = Config::default();
            let pods = api_server.reachable_pods().await;
            let watcher_stream = watcher(pods, watcher_config).applied_objects();

            let config_clone = Arc::clone(&config_arc);
            let tracked_pods_clone = Arc::clone(&tracked_pods);

            let filtered_stream = watcher_stream.filter_map(move |obj_res| {
                let config_inner = Arc::clone(&config_clone);

                async move {
                    match obj_res {
                        Ok(pod) => {
                            if PodInfo::should_include(&pod, &config_inner) {
                                Some(Ok(pod))
                            } else {
                                None
                            }
                        }
                        Err(e) => Some(Err(e)),
                    }
                }
            });

            let tracked_pods_clone2 = Arc::clone(&tracked_pods_clone);
            let app_context_clone = Arc::clone(&app_context);
            let config_clone2 = Arc::clone(&config_arc);
            let api_server_clone = Arc::clone(&api_server);

            match filtered_stream
                .try_for_each(move |pod| {
                    let tracked_pods_inner = Arc::clone(&tracked_pods_clone2);
                    let app_context_inner = Arc::clone(&app_context_clone);
                    let config_inner = Arc::clone(&config_clone2);
                    let api_server = Arc::clone(&api_server_clone);

                    async move {
                        let pod_info = discovered_pod(&pod, &config_inner, &api_server.addresses);

                        if let Some(pod_info) = pod_info {
                            if pod.metadata.deletion_timestamp.is_some() {
                                handle_pod_deletion(
                                    &pod_info,
                                    tracked_pods_inner,
                                    app_context_inner,
                                    port,
                                    config_inner.pd_mode,
                                )
                                .await;
                            } else {
                                handle_pod_event(
                                    &pod_info,
                                    tracked_pods_inner,
                                    app_context_inner,
                                    port,
                                    config_inner.pd_mode,
                                )
                                .await;
                            }
                        }
                        Ok(())
                    }
                })
                .await
            {
                Ok(_) => {
                    retry_delay = Duration::from_secs(1);
                }
                Err(err) => {
                    error!("Error in Kubernetes watcher: {}", err);
                    warn!(
                        "Retrying in {} seconds with exponential backoff",
                        retry_delay.as_secs()
                    );
                    time::sleep(retry_delay).await;

                    retry_delay = std::cmp::min(retry_delay * 2, MAX_RETRY_DELAY);
                }
            }

            warn!(
                "Kubernetes watcher exited, restarting in {} seconds",
                config_arc.check_interval.as_secs()
            );
            time::sleep(config_arc.check_interval).await;
        }
    });

    Ok(handle)
}

// A relabeled Pod or replacement ordinal can have the same name, IP, and
// readiness as the tracked Pod. Registry absence must trigger registration.
fn should_reconcile_worker(
    tracked: bool,
    url: &str,
    registry: &crate::core::WorkerRegistry,
) -> bool {
    !registry.is_draining_url(url) && (!tracked || registry.get_by_url(url).is_none())
}

async fn handle_pod_event(
    pod_info: &PodInfo,
    tracked_pods: Arc<Mutex<HashSet<PodInfo>>>,
    app_context: Arc<AppContext>,
    port: u16,
    pd_mode: bool,
) {
    if !pod_info.is_healthy() {
        return;
    }
    for worker in pod_info.workers(port, pd_mode) {
        add_discovered_worker(pod_info, &worker, &tracked_pods, &app_context).await;
    }
}

async fn add_discovered_worker(
    pod_info: &PodInfo,
    worker: &DiscoveredWorker,
    tracked_pods: &Arc<Mutex<HashSet<PodInfo>>>,
    app_context: &Arc<AppContext>,
) {
    let worker_url = worker.url.clone();
    {
        // Track whether to add and get count in single lock acquisition
        let (should_add, tracked_count) = {
            let mut tracker = match tracked_pods.lock() {
                Ok(tracker) => tracker,
                Err(e) => {
                    error!("Failed to acquire tracked_pods lock: {}", e);
                    return;
                }
            };

            let should_add = should_reconcile_worker(
                tracker.contains(pod_info),
                &worker_url,
                &app_context.worker_registry,
            );
            tracker.insert(pod_info.clone());
            (should_add, tracker.len())
        };

        if should_add {
            info!(
                "Adding pod: {} | type: {:?} | url: {}",
                pod_info.name, pod_info.pod_type, worker_url
            );

            let worker_type = worker.worker_type.clone();
            let bootstrap_port = worker.bootstrap_port;

            let config = WorkerConfigRequest {
                url: worker_url.clone(),
                model_id: None,
                worker_type,
                priority: None,
                cost: None,
                runtime: None,
                labels: worker.labels.clone(),
                bootstrap_port,
                tokenizer_path: None,
                reasoning_parser: None,
                tool_parser: None,
                chat_template: None,
                api_key: app_context.router_config.api_key.clone(),
                health_check_timeout_secs: app_context.router_config.health_check.timeout_secs,
                health_check_interval_secs: app_context
                    .router_config
                    .health_check
                    .check_interval_secs,
                health_success_threshold: app_context.router_config.health_check.success_threshold,
                health_failure_threshold: app_context.router_config.health_check.failure_threshold,
                disable_health_check: app_context.router_config.health_check.disable_health_check,
                max_connection_attempts: app_context.router_config.health_check.success_threshold
                    * 20,
                dp_aware: app_context.router_config.dp_aware,
            };

            let job = Job::AddWorker {
                config: Box::new(config.clone()),
            };

            if let Some(job_queue) = app_context.worker_job_queue.get() {
                match job_queue.submit(job).await {
                    Ok(_) => {
                        debug!("Worker addition job submitted for: {}", worker_url);

                        // Layer 4: Record successful registration from K8s discovery
                        Metrics::record_discovery_registration(
                            metrics_labels::DISCOVERY_KUBERNETES,
                            metrics_labels::REGISTRATION_SUCCESS,
                        );

                        // Update workers discovered gauge (using count from initial lock)
                        Metrics::set_discovery_workers_discovered(
                            metrics_labels::DISCOVERY_KUBERNETES,
                            tracked_count,
                        );
                    }
                    Err(e) => {
                        error!(
                            "Failed to submit worker addition job for {}: {}",
                            worker_url, e
                        );

                        // Layer 4: Record failed registration
                        Metrics::record_discovery_registration(
                            metrics_labels::DISCOVERY_KUBERNETES,
                            metrics_labels::REGISTRATION_FAILED,
                        );

                        if let Ok(mut tracker) = tracked_pods.lock() {
                            tracker.remove(pod_info);
                        }
                    }
                }
            } else {
                debug!(
                    "JobQueue not initialized, skipping async worker addition for: {}",
                    worker_url
                );
            }
        } else {
            // Pod already tracked - this is a duplicate event
            Metrics::record_discovery_registration(
                metrics_labels::DISCOVERY_KUBERNETES,
                metrics_labels::REGISTRATION_DUPLICATE,
            );
        }
    }
}

async fn handle_pod_deletion(
    pod_info: &PodInfo,
    tracked_pods: Arc<Mutex<HashSet<PodInfo>>>,
    app_context: Arc<AppContext>,
    port: u16,
    pd_mode: bool,
) {
    let worker_urls: Vec<String> = pod_info
        .workers(port, pd_mode)
        .into_iter()
        .map(|worker| worker.url)
        .collect();

    // Remove pod and get remaining count in single lock acquisition
    let (was_tracked, remaining_count) = {
        let mut tracked = match tracked_pods.lock() {
            Ok(tracked) => tracked,
            Err(e) => {
                error!("Failed to acquire tracked_pods lock during deletion: {}", e);
                return;
            }
        };
        let removed = tracked.remove(pod_info);
        (removed, tracked.len())
    };

    if was_tracked {
        info!(
            "Removing pod: {} | type: {:?} | urls: {:?}",
            pod_info.name, pod_info.pod_type, worker_urls
        );

        for worker_url in &worker_urls {
            let job = Job::RemoveWorker {
                url: worker_url.clone(),
            };

            if let Some(job_queue) = app_context.worker_job_queue.get() {
                if let Err(e) = job_queue.submit(job).await {
                    error!(
                        "Failed to submit worker removal job for {}: {}",
                        worker_url, e
                    );
                } else {
                    debug!("Submitted worker removal job for {}", worker_url);

                    // Layer 4: Record deregistration from K8s pod deletion
                    Metrics::record_discovery_deregistration(
                        metrics_labels::DISCOVERY_KUBERNETES,
                        metrics_labels::DEREGISTRATION_POD_DELETED,
                    );

                    // Update workers discovered gauge (using count from initial lock)
                    Metrics::set_discovery_workers_discovered(
                        metrics_labels::DISCOVERY_KUBERNETES,
                        remaining_count,
                    );
                }
            } else {
                error!(
                    "JobQueue not initialized, cannot remove worker {}",
                    worker_url
                );
            }
        }
    } else {
        debug!(
            "Pod deletion event for untracked/already removed pod: {} (type: {:?}). Worker URLs: {:?}",
            pod_info.name, pod_info.pod_type, worker_urls
        );
    }
}

/// Start router node discovery for mesh cluster
async fn start_router_discovery(
    config: Arc<ServiceDiscoveryConfig>,
    api_server: Arc<ApiServer>,
    cluster_state: ClusterState,
    default_mesh_port: u16,
) {
    use std::collections::HashMap;

    let mut retry_delay = Duration::from_secs(1);
    const MAX_RETRY_DELAY: Duration = Duration::from_secs(300);

    loop {
        let watcher_config = Config::default();
        let pods = api_server.reachable_pods().await;
        let watcher_stream = watcher(pods, watcher_config).applied_objects();

        let config_clone = Arc::clone(&config);

        let filtered_stream = watcher_stream.filter_map(move |obj_res| {
            let config_inner = Arc::clone(&config_clone);

            async move {
                match obj_res {
                    Ok(pod) => {
                        // Check if this pod matches router selector
                        if PodInfo::matches_selector(&pod, &config_inner.router_selector) {
                            Some(Ok(pod))
                        } else {
                            None
                        }
                    }
                    Err(e) => Some(Err(e)),
                }
            }
        });

        let config_clone2 = Arc::clone(&config);
        let cluster_state_clone2 = cluster_state.clone();
        let api_server_clone = Arc::clone(&api_server);

        match filtered_stream
            .try_for_each(move |pod| {
                let config_inner = Arc::clone(&config_clone2);
                let cluster_state_inner = cluster_state_clone2.clone();
                let api_server = Arc::clone(&api_server_clone);

                async move {
                    let pod_info = discovered_pod(&pod, &config_inner, &api_server.addresses);

                    if let Some(pod_info) = pod_info {
                        if pod_info.is_router {
                            let node_address = pod_info.mesh_address(default_mesh_port);

                            if pod.metadata.deletion_timestamp.is_some() {
                                // Pod is being deleted, mark node as Down
                                let mut state = cluster_state_inner.write();
                                if let Some(node) = state.get_mut(&pod_info.name) {
                                    node.status = NodeStatus::Down as i32;
                                    node.version += 1;
                                    info!(
                                        "Router node {} marked as Down (pod deleted)",
                                        pod_info.name
                                    );
                                } else {
                                    debug!(
                                        "Router node {} not found in cluster state (already removed)",
                                        pod_info.name
                                    );
                                }
                            } else if pod_info.is_healthy() {
                                // Pod is healthy, add or update node in cluster state
                                let mut state = cluster_state_inner.write();
                                let existing_version = state
                                    .get(&pod_info.name)
                                    .map(|n| n.version)
                                    .unwrap_or(0);

                                let node_state = NodeState {
                                    name: pod_info.name.clone(),
                                    address: node_address,
                                    status: NodeStatus::Alive as i32,
                                    version: existing_version + 1,
                                    metadata: HashMap::new(),
                                };

                                state.insert(pod_info.name.clone(), node_state.clone());
                                info!(
                                    "Router node {} added/updated in mesh cluster (address: {})",
                                    pod_info.name, node_state.address
                                );
                            } else {
                                // Pod is not healthy, mark as Suspected
                                let mut state = cluster_state_inner.write();
                                if let Some(node) = state.get_mut(&pod_info.name) {
                                    if node.status != NodeStatus::Down as i32 {
                                        node.status = NodeStatus::Suspected as i32;
                                        node.version += 1;
                                        debug!(
                                            "Router node {} marked as Suspected (pod not healthy)",
                                            pod_info.name
                                        );
                                    }
                                }
                            }
                        }
                    }
                    Ok(())
                }
            })
            .await
        {
            Ok(_) => {
                retry_delay = Duration::from_secs(1);
            }
            Err(err) => {
                error!("Error in router discovery watcher: {}", err);
                warn!(
                    "Retrying router discovery in {} seconds with exponential backoff",
                    retry_delay.as_secs()
                );
                time::sleep(retry_delay).await;

                retry_delay = std::cmp::min(retry_delay * 2, MAX_RETRY_DELAY);
            }
        }

        warn!(
            "Router discovery watcher exited, restarting in {} seconds",
            config.check_interval.as_secs()
        );
        time::sleep(config.check_interval).await;
    }
}

#[cfg(test)]
mod tests {
    use k8s_openapi::{
        api::core::v1::{Pod, PodCondition, PodSpec, PodStatus},
        apimachinery::pkg::apis::meta::v1::{ObjectMeta, Time},
    };

    use super::*;

    const TEST_CA_CERTIFICATE: &str = "\
-----BEGIN CERTIFICATE-----
MIIBkTCCATegAwIBAgIUKM/LKCDdCsMM0TWxvY1yol2rlMcwCgYIKoZIzj0EAwIw
HTEbMBkGA1UEAwwSa3ViZXJuZXRlcy10ZXN0LWNhMCAXDTI2MTIwNzA0MDY1NFoY
DzIxMjYxMTEzMDQwNjU0WjAdMRswGQYDVQQDDBJrdWJlcm5ldGVzLXRlc3QtY2Ew
WTATBgcqhkjOPQIBBggqhkjOPQMBBwNCAASvoKfVvtTmAWO09QONRf/cnvBXAOWy
ZljqXqcQkUd7a800Mo+yGxTmLvwSGrPrfp2MWJDckzqI/8QdBqTS6iKxo1MwUTAd
BgNVHQ4EFgQUKjmHwE5iCwo5EbefgE9OR3dM7AwwHwYDVR0jBBgwFoAUKjmHwE5i
Cwo5EbefgE9OR3dM7AwwDwYDVR0TAQH/BAUwAwEB/zAKBggqhkjOPQQDAgNIADBF
AiEAlfT1jcVvciRsu7I6ev/xcb60adLaWLPyVtoQtNMltq4CIEZO3R6yLdmPlcj4
GGBKxsSzMrUTfk1cEu/ZzzPHLip4
-----END CERTIFICATE-----
";

    fn test_kube_api_connection(dir: &std::path::Path) -> KubeApiConnection {
        let ca_file = dir.join("ca.crt");
        let token_file = dir.join("token");
        std::fs::write(&ca_file, TEST_CA_CERTIFICATE).unwrap();
        std::fs::write(&token_file, "test-token").unwrap();
        KubeApiConnection {
            server: "https://kubernetes-api:6443".to_string(),
            tls_server_name: "kubernetes.default.svc".to_string(),
            ca_file: ca_file.display().to_string(),
            token_file: token_file.display().to_string(),
        }
    }

    /// kube's AuthInfo has no PartialEq outside its own tests.
    fn same_auth_info(a: &kube::config::AuthInfo, b: &kube::config::AuthInfo) -> bool {
        serde_json::to_value(a).unwrap() == serde_json::to_value(b).unwrap()
    }

    /// Starts discovery from `connection`, with KUBECONFIG naming a file that
    /// is not a kubeconfig. The callers are serial: it sets the environment.
    async fn start_test_discovery(
        dir: &std::path::Path,
        connection: &KubeApiConnection,
    ) -> anyhow::Result<task::JoinHandle<()>> {
        let kubeconfig = dir.join("kubeconfig");
        std::fs::write(&kubeconfig, "not a kubeconfig").unwrap();
        let environment = [
            ("KUBECONFIG", kubeconfig.to_str().unwrap()),
            ("CI_ROUTER_KUBE_API_SERVER", &connection.server),
            (
                "CI_ROUTER_KUBE_TLS_SERVER_NAME",
                &connection.tls_server_name,
            ),
            ("CI_ROUTER_KUBE_CA_FILE", &connection.ca_file),
            ("CI_ROUTER_KUBE_TOKEN_FILE", &connection.token_file),
        ];
        for (name, value) in environment {
            std::env::set_var(name, value);
        }
        let config = ServiceDiscoveryConfig {
            enabled: true,
            namespace: Some("test".to_string()),
            ..Default::default()
        };

        let discovery =
            start_service_discovery(config, create_test_app_context().await, None, None).await;
        for (name, _) in environment {
            std::env::remove_var(name);
        }
        discovery
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn test_discovery_starts_without_reading_the_ambient_kubeconfig() {
        let dir = tempfile::tempdir().unwrap();
        let connection = test_kube_api_connection(dir.path());

        let discovery = start_test_discovery(dir.path(), &connection).await;

        discovery.unwrap().abort();
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn test_discovery_without_a_token_file_does_not_start() {
        let dir = tempfile::tempdir().unwrap();
        let connection = test_kube_api_connection(dir.path());
        std::fs::remove_file(&connection.token_file).unwrap();

        let discovery = start_test_discovery(dir.path(), &connection).await;

        assert!(discovery.is_err());
    }

    #[test]
    fn test_client_config_refuses_a_plain_http_api_server() {
        let dir = tempfile::tempdir().unwrap();
        let mut connection = test_kube_api_connection(dir.path());
        connection.server = "http://kubernetes-api:6443".to_string();

        assert!(connection.client_config().is_err());
    }

    #[test]
    fn test_client_config_authenticates_with_the_token_file_only() {
        let dir = tempfile::tempdir().unwrap();
        let connection = test_kube_api_connection(dir.path());
        let token_file = connection.token_file.clone();

        let config = connection.client_config().unwrap();

        assert_eq!(config.cluster_url, "https://kubernetes-api:6443");
        assert_eq!(
            config.tls_server_name.as_deref(),
            Some("kubernetes.default.svc")
        );
        assert_eq!(
            config.root_cert.map(|certificates| certificates.len()),
            Some(1)
        );
        let token_file_only = kube::config::AuthInfo {
            token_file: Some(token_file),
            ..Default::default()
        };
        assert!(same_auth_info(&config.auth_info, &token_file_only));
    }

    #[test]
    fn test_client_config_refuses_a_ca_file_without_a_certificate() {
        let dir = tempfile::tempdir().unwrap();
        let connection = test_kube_api_connection(dir.path());
        std::fs::write(&connection.ca_file, "not a certificate").unwrap();

        assert!(connection.client_config().is_err());
    }

    #[test]
    fn test_tracked_worker_rejoins_with_the_same_url_after_withdrawal() {
        let registry = crate::core::WorkerRegistry::new();
        let url = "http://1.2.3.4:30000";
        let id = registry.register(Arc::new(crate::core::BasicWorkerBuilder::new(url).build()));
        assert!(!should_reconcile_worker(true, url, &registry));
        registry.begin_drain(&id).unwrap();
        assert!(!should_reconcile_worker(true, url, &registry));
        assert!(!should_reconcile_worker(false, url, &registry));
        assert!(registry.finish_drain(&id));
        assert!(should_reconcile_worker(true, url, &registry));
        registry.register(Arc::new(crate::core::BasicWorkerBuilder::new(url).build()));
        assert!(!should_reconcile_worker(true, url, &registry));
    }

    #[test]
    fn test_new_discovery_instance_excludes_traffic_ineligible_pod() {
        let mut pod = create_k8s_pod(
            Some("worker-0"),
            Some("1.2.3.4"),
            Some("Running"),
            Some("True"),
            None,
        );
        let selector = HashMap::from([
            (
                "app.kubernetes.io/component".into(),
                "inference-worker".into(),
            ),
            ("confidential.ai/traffic-eligible".into(), "true".into()),
        ]);
        pod.metadata.labels = Some(std::collections::BTreeMap::from([
            (
                "app.kubernetes.io/component".into(),
                "inference-worker".into(),
            ),
            ("confidential.ai/traffic-eligible".into(), "false".into()),
        ]));
        assert!(!PodInfo::matches_selector(&pod, &selector));
        pod.metadata
            .labels
            .as_mut()
            .unwrap()
            .insert("confidential.ai/traffic-eligible".into(), "true".into());
        assert!(PodInfo::matches_selector(&pod, &selector));
    }

    fn create_k8s_pod(
        name: Option<&str>,
        ip: Option<&str>,
        phase: Option<&str>,
        ready_status: Option<&str>,
        deletion_timestamp: Option<Time>,
    ) -> Pod {
        let mut pod = Pod {
            metadata: ObjectMeta {
                name: name.map(String::from),
                deletion_timestamp,
                ..Default::default()
            },
            spec: Some(PodSpec::default()),
            status: None,
        };

        if ip.is_some() || phase.is_some() || ready_status.is_some() {
            let mut pod_status = PodStatus {
                pod_ip: ip.map(String::from),
                phase: phase.map(String::from),
                conditions: None,
                ..Default::default()
            };

            if let Some(status_str) = ready_status {
                let condition = PodCondition {
                    type_: "Ready".to_string(),
                    status: status_str.to_string(),
                    last_probe_time: None,
                    last_transition_time: None,
                    message: None,
                    reason: None,
                    observed_generation: None,
                };
                pod_status.conditions = Some(vec![condition]);
            }
            pod.status = Some(pod_status);
        }
        pod
    }

    fn create_pd_k8s_pod(name: &str, ip: &str, pod_type: &str, bootstrap_port: Option<u16>) -> Pod {
        let mut labels = std::collections::BTreeMap::new();
        labels.insert("app".to_string(), "sglang".to_string());
        labels.insert("component".to_string(), pod_type.to_string());

        let mut annotations = std::collections::BTreeMap::new();
        if let Some(port) = bootstrap_port {
            annotations.insert("sglang.ai/bootstrap-port".to_string(), port.to_string());
        }

        Pod {
            metadata: ObjectMeta {
                name: Some(name.to_string()),
                labels: Some(labels),
                annotations: Some(annotations),
                ..Default::default()
            },
            spec: Some(PodSpec::default()),
            status: Some(PodStatus {
                pod_ip: Some(ip.to_string()),
                phase: Some("Running".to_string()),
                conditions: Some(vec![PodCondition {
                    type_: "Ready".to_string(),
                    status: "True".to_string(),
                    last_probe_time: None,
                    last_transition_time: None,
                    message: None,
                    reason: None,
                    observed_generation: None,
                }]),
                ..Default::default()
            }),
        }
    }

    async fn create_test_app_context() -> Arc<AppContext> {
        use crate::{
            config::RouterConfig, core::WorkerService, middleware::TokenBucket,
            observability::inflight_tracker::InFlightRequestTracker,
        };

        let router_config = RouterConfig::builder()
            .worker_startup_timeout_secs(1)
            .build_unchecked();

        let worker_registry = Arc::new(crate::core::WorkerRegistry::new());
        let worker_job_queue = Arc::new(std::sync::OnceLock::new());

        // Note: Using uninitialized queue for tests to avoid spawning background workers
        // Jobs submitted during tests will queue but not be processed
        Arc::new(AppContext {
            client: reqwest::Client::new(),
            router_config: router_config.clone(),
            rate_limiter: Some(Arc::new(TokenBucket::new(1000, 1000))),
            worker_registry: worker_registry.clone(),
            policy_registry: Arc::new(crate::policies::PolicyRegistry::new(
                router_config.policy.clone(),
            )),
            reasoning_parser_factory: None,
            tool_parser_factory: None,
            router_manager: None,
            response_storage: Arc::new(data_connector::MemoryResponseStorage::new()),
            conversation_storage: Arc::new(data_connector::MemoryConversationStorage::new()),
            conversation_item_storage: Arc::new(
                data_connector::MemoryConversationItemStorage::new(),
            ),
            load_monitor: None,
            configured_reasoning_parser: None,
            configured_tool_parser: None,
            worker_job_queue: worker_job_queue.clone(),
            workflow_engines: Arc::new(std::sync::OnceLock::new()),
            mcp_manager: Arc::new(std::sync::OnceLock::new()),
            tokenizer_registry: Arc::new(crate::tokenizer::registry::TokenizerRegistry::new()),
            #[cfg(feature = "wasm")]
            wasm_manager: None,
            worker_service: Arc::new(WorkerService::new(
                worker_registry,
                worker_job_queue,
                router_config,
            )),
            inflight_tracker: InFlightRequestTracker::new(),
        })
    }

    fn create_pd_config() -> ServiceDiscoveryConfig {
        let mut prefill_selector = HashMap::new();
        prefill_selector.insert("app".to_string(), "sglang".to_string());
        prefill_selector.insert("component".to_string(), "prefill".to_string());

        let mut decode_selector = HashMap::new();
        decode_selector.insert("app".to_string(), "sglang".to_string());
        decode_selector.insert("component".to_string(), "decode".to_string());

        ServiceDiscoveryConfig {
            enabled: true,
            selector: HashMap::new(),
            check_interval: Duration::from_secs(60),
            port: 8080,
            namespace: None,
            pd_mode: true,
            prefill_selector,
            decode_selector,
            bootstrap_port_annotation: "sglang.ai/bootstrap-port".to_string(),
            router_selector: HashMap::new(),
            router_mesh_port_annotation: "sglang.ai/ha-port".to_string(),
            igw_mode: false,
        }
    }

    fn create_regular_k8s_pod(name: &str, ip: &str) -> Pod {
        let mut labels = std::collections::BTreeMap::new();
        labels.insert("app".to_string(), "regular-worker".to_string());

        Pod {
            metadata: ObjectMeta {
                name: Some(name.to_string()),
                labels: Some(labels),
                ..Default::default()
            },
            spec: Some(PodSpec::default()),
            status: Some(PodStatus {
                pod_ip: Some(ip.to_string()),
                phase: Some("Running".to_string()),
                conditions: Some(vec![PodCondition {
                    type_: "Ready".to_string(),
                    status: "True".to_string(),
                    last_probe_time: None,
                    last_transition_time: None,
                    message: None,
                    reason: None,
                    observed_generation: None,
                }]),
                ..Default::default()
            }),
        }
    }

    #[test]
    fn test_pod_info_should_include() {
        let config = create_pd_config();

        let prefill_pod = create_pd_k8s_pod("prefill-pod", "10.0.0.1", "prefill", Some(8081));
        assert!(PodInfo::should_include(&prefill_pod, &config));

        let decode_pod = create_pd_k8s_pod("decode-pod", "10.0.0.2", "decode", None);
        assert!(PodInfo::should_include(&decode_pod, &config));

        let unmatched_pod = create_pd_k8s_pod("other-pod", "10.0.0.3", "other", None);
        assert!(!PodInfo::should_include(&unmatched_pod, &config));

        let mut regular_config = ServiceDiscoveryConfig::default();
        regular_config
            .selector
            .insert("app".to_string(), "sglang".to_string());
        regular_config.pd_mode = false;

        let regular_pod = create_pd_k8s_pod("worker-pod", "10.0.0.4", "worker", None);
        assert!(PodInfo::should_include(&regular_pod, &regular_config));
    }

    #[test]
    fn test_should_include_regular_pod_in_pd_igw_mode() {
        let mut config = create_pd_config();
        config.igw_mode = true;
        config
            .selector
            .insert("app".to_string(), "regular-worker".to_string());

        let regular_pod = create_regular_k8s_pod("regular-pod", "10.0.0.5");
        assert!(PodInfo::should_include(&regular_pod, &config));

        let pod_info = PodInfo::from_pod(&regular_pod, Some(&config)).unwrap();
        assert_eq!(pod_info.pod_type, Some(PodType::Regular));
    }

    #[test]
    fn test_should_exclude_regular_pod_in_pd_mode_without_igw() {
        let mut config = create_pd_config();
        config.igw_mode = false;
        config
            .selector
            .insert("app".to_string(), "regular-worker".to_string());

        let regular_pod = create_regular_k8s_pod("regular-pod", "10.0.0.5");
        assert!(!PodInfo::should_include(&regular_pod, &config));
    }

    #[test]
    fn test_service_discovery_config_default() {
        let config = ServiceDiscoveryConfig::default();
        assert!(!config.enabled);
        assert!(config.selector.is_empty());
        assert_eq!(config.check_interval, Duration::from_secs(60));
        assert_eq!(config.port, 8000);
        assert!(config.namespace.is_none());
        assert!(!config.pd_mode);
        assert!(config.prefill_selector.is_empty());
        assert!(config.decode_selector.is_empty());
        assert_eq!(config.bootstrap_port_annotation, "sglang.ai/bootstrap-port");
    }

    #[test]
    fn test_pod_type_enum() {
        let prefill = PodType::Prefill;
        let decode = PodType::Decode;
        let regular = PodType::Regular;

        assert_eq!(format!("{:?}", prefill), "Prefill");
        assert_eq!(format!("{:?}", decode), "Decode");
        assert_eq!(format!("{:?}", regular), "Regular");
    }

    #[test]
    fn test_pod_info_from_pod_valid() {
        let k8s_pod = create_k8s_pod(
            Some("test-pod"),
            Some("10.0.0.1"),
            Some("Running"),
            Some("True"),
            None,
        );
        let pod_info = PodInfo::from_pod(&k8s_pod, None).unwrap();
        assert_eq!(pod_info.name, "test-pod");
        assert_eq!(pod_info.ip.to_string(), "10.0.0.1");
        assert_eq!(pod_info.status, "Running");
        assert!(pod_info.is_ready);
        assert!(pod_info.pod_type.is_none());
        assert!(pod_info.bootstrap_port.is_none());
    }

    #[test]
    fn test_pod_info_from_pod_with_pd_config_prefill() {
        let k8s_pod = create_pd_k8s_pod("prefill-pod", "10.0.0.1", "prefill", Some(8081));
        let config = create_pd_config();

        let pod_info = PodInfo::from_pod(&k8s_pod, Some(&config)).unwrap();
        assert_eq!(pod_info.name, "prefill-pod");
        assert_eq!(pod_info.ip.to_string(), "10.0.0.1");
        assert_eq!(pod_info.status, "Running");
        assert!(pod_info.is_ready);
        assert_eq!(pod_info.pod_type, Some(PodType::Prefill));
        assert_eq!(pod_info.bootstrap_port, Some(8081));
    }

    #[test]
    fn test_pod_info_from_pod_with_pd_config_decode() {
        let k8s_pod = create_pd_k8s_pod("decode-pod", "10.0.0.2", "decode", None);
        let config = create_pd_config();

        let pod_info = PodInfo::from_pod(&k8s_pod, Some(&config)).unwrap();
        assert_eq!(pod_info.name, "decode-pod");
        assert_eq!(pod_info.ip.to_string(), "10.0.0.2");
        assert_eq!(pod_info.status, "Running");
        assert!(pod_info.is_ready);
        assert_eq!(pod_info.pod_type, Some(PodType::Decode));
        assert!(pod_info.bootstrap_port.is_none());
    }

    #[test]
    fn test_pod_info_from_pod_with_pd_config_regular_mode() {
        let k8s_pod = create_pd_k8s_pod("regular-pod", "10.0.0.3", "worker", None);
        let mut config = create_pd_config();
        config.pd_mode = false;

        let pod_info = PodInfo::from_pod(&k8s_pod, Some(&config)).unwrap();
        assert_eq!(pod_info.name, "regular-pod");
        assert_eq!(pod_info.ip.to_string(), "10.0.0.3");
        assert_eq!(pod_info.status, "Running");
        assert!(pod_info.is_ready);
        assert_eq!(pod_info.pod_type, Some(PodType::Regular));
        assert!(pod_info.bootstrap_port.is_none());
    }

    #[test]
    fn test_pod_info_from_pod_with_pd_config_unmatched_labels() {
        let k8s_pod = create_pd_k8s_pod("unknown-pod", "10.0.0.4", "unknown", None);
        let config = create_pd_config();

        let pod_info = PodInfo::from_pod(&k8s_pod, Some(&config)).unwrap();
        assert_eq!(pod_info.name, "unknown-pod");
        assert_eq!(pod_info.ip.to_string(), "10.0.0.4");
        assert_eq!(pod_info.status, "Running");
        assert!(pod_info.is_ready);
        assert_eq!(pod_info.pod_type, Some(PodType::Regular));
        assert!(pod_info.bootstrap_port.is_none());
    }

    #[test]
    fn test_pod_info_from_pod_with_pd_config_invalid_bootstrap_port() {
        let mut pod = create_pd_k8s_pod("prefill-pod", "10.0.0.1", "prefill", None);
        pod.metadata.annotations.as_mut().unwrap().insert(
            "sglang.ai/bootstrap-port".to_string(),
            "invalid".to_string(),
        );
        let config = create_pd_config();

        let pod_info = PodInfo::from_pod(&pod, Some(&config)).unwrap();
        assert_eq!(pod_info.pod_type, Some(PodType::Prefill));
        assert!(pod_info.bootstrap_port.is_none());
    }

    #[test]
    fn test_pod_info_from_pod_not_ready() {
        let k8s_pod = create_k8s_pod(
            Some("test-pod"),
            Some("10.0.0.1"),
            Some("Running"),
            Some("False"),
            None,
        );
        let pod_info = PodInfo::from_pod(&k8s_pod, None).unwrap();
        assert!(!pod_info.is_ready);
    }

    #[test]
    fn test_pod_info_from_pod_no_conditions() {
        let k8s_pod = create_k8s_pod(
            Some("test-pod"),
            Some("10.0.0.1"),
            Some("Running"),
            None,
            None,
        );
        let pod_info = PodInfo::from_pod(&k8s_pod, None).unwrap();
        assert!(!pod_info.is_ready);
    }

    #[test]
    fn test_pod_info_from_pod_missing_name() {
        let k8s_pod = create_k8s_pod(None, Some("10.0.0.1"), Some("Running"), Some("True"), None);
        assert!(PodInfo::from_pod(&k8s_pod, None).is_none());
    }

    #[test]
    fn test_pod_info_from_pod_missing_ip() {
        let k8s_pod = create_k8s_pod(Some("test-pod"), None, Some("Running"), Some("True"), None);
        assert!(PodInfo::from_pod(&k8s_pod, None).is_none());
    }

    #[test]
    fn test_pod_info_from_pod_missing_status_phase() {
        let k8s_pod = create_k8s_pod(Some("test-pod"), Some("10.0.0.1"), None, Some("True"), None);
        let pod_info = PodInfo::from_pod(&k8s_pod, None).unwrap();
        assert_eq!(pod_info.status, "Unknown");
    }

    #[test]
    fn test_pod_info_from_pod_no_status_object() {
        let mut k8s_pod = create_k8s_pod(Some("test-pod"), None, None, None, None);
        k8s_pod.status = None;
        assert!(PodInfo::from_pod(&k8s_pod, None).is_none());
    }

    #[test]
    fn test_pod_info_is_healthy() {
        let healthy_pod = PodInfo {
            name: "p1".into(),
            ip: "1.1.1.1".parse().unwrap(),
            status: "Running".into(),
            is_ready: true,
            pod_type: None,
            bootstrap_port: None,
            is_router: false,
            mesh_port: None,
            pair_ports: None,
        };
        assert!(healthy_pod.is_healthy());

        let not_ready_pod = PodInfo {
            name: "p2".into(),
            ip: "1.1.1.2".parse().unwrap(),
            status: "Running".into(),
            is_ready: false,
            pod_type: None,
            bootstrap_port: None,
            is_router: false,
            mesh_port: None,
            pair_ports: None,
        };
        assert!(!not_ready_pod.is_healthy());

        let not_running_pod = PodInfo {
            name: "p3".into(),
            ip: "1.1.1.3".parse().unwrap(),
            status: "Pending".into(),
            is_ready: true,
            pod_type: None,
            bootstrap_port: None,
            is_router: false,
            mesh_port: None,
            pair_ports: None,
        };
        assert!(!not_running_pod.is_healthy());
    }

    #[test]
    fn test_pod_info_equality_with_pod_type() {
        let pod1 = PodInfo {
            name: "pod1".into(),
            ip: "1.2.3.4".parse().unwrap(),
            status: "Running".into(),
            is_ready: true,
            pod_type: Some(PodType::Prefill),
            bootstrap_port: Some(8081),
            is_router: false,
            mesh_port: None,
            pair_ports: None,
        };

        let pod2 = PodInfo {
            name: "pod1".into(),
            ip: "1.2.3.4".parse().unwrap(),
            status: "Running".into(),
            is_ready: true,
            pod_type: Some(PodType::Prefill),
            bootstrap_port: Some(8081),
            is_router: false,
            mesh_port: None,
            pair_ports: None,
        };

        let pod3 = PodInfo {
            name: "pod1".into(),
            ip: "1.2.3.4".parse().unwrap(),
            status: "Running".into(),
            is_ready: true,
            pod_type: Some(PodType::Decode),
            bootstrap_port: None,
            is_router: false,
            mesh_port: None,
            pair_ports: None,
        };

        assert_eq!(pod1, pod2);
        assert_ne!(pod1, pod3);
    }

    #[tokio::test]
    async fn test_handle_pod_event_add_unhealthy_pod() {
        let app_context = create_test_app_context().await;
        let tracked_pods = Arc::new(Mutex::new(HashSet::new()));
        let pod_info = PodInfo {
            name: "pod1".into(),
            ip: "1.2.3.4".parse().unwrap(),
            status: "Pending".into(),
            is_ready: false,
            pod_type: None,
            bootstrap_port: None,
            is_router: false,
            mesh_port: None,
            pair_ports: None,
        };
        let port = 8080u16;

        handle_pod_event(
            &pod_info,
            Arc::clone(&tracked_pods),
            Arc::clone(&app_context),
            port,
            false, // pd_mode = false
        )
        .await;

        assert!(!tracked_pods.lock().unwrap().contains(&pod_info));
    }

    #[tokio::test]
    async fn test_handle_pod_deletion_non_existing_pod() {
        let app_context = create_test_app_context().await;
        let tracked_pods = Arc::new(Mutex::new(HashSet::new()));
        let pod_info = PodInfo {
            name: "pod1".into(),
            ip: "1.2.3.4".parse().unwrap(),
            status: "Running".into(),
            is_ready: true,
            pod_type: None,
            bootstrap_port: None,
            is_router: false,
            mesh_port: None,
            pair_ports: None,
        };
        let port = 8080u16;

        handle_pod_deletion(
            &pod_info,
            Arc::clone(&tracked_pods),
            Arc::clone(&app_context),
            port,
            false,
        )
        .await;

        assert!(tracked_pods.lock().unwrap().is_empty());
    }

    fn create_pair_k8s_pod(name: &str, ip: &str, ports: &[(&str, &str)]) -> Pod {
        // One pod matched by both selectors: the chart's paired PD layout
        // labels the pod for prefill and for decode.
        let mut pod = create_pd_k8s_pod(name, ip, "prefill", Some(8998));
        let labels = pod.metadata.labels.as_mut().unwrap();
        labels.insert("pd-pair".to_string(), "true".to_string());
        let annotations = pod.metadata.annotations.as_mut().unwrap();
        for (key, value) in ports {
            annotations.insert(key.to_string(), value.to_string());
        }
        pod
    }

    fn create_pair_config() -> ServiceDiscoveryConfig {
        let mut config = create_pd_config();
        config.prefill_selector = HashMap::from([("pd-pair".to_string(), "true".to_string())]);
        config.decode_selector = HashMap::from([("pd-pair".to_string(), "true".to_string())]);
        config
    }

    #[test]
    fn test_pair_pod_serves_its_prefill_and_decode_port_as_one_pair() {
        let pod = create_pair_k8s_pod(
            "pair-a",
            "10.0.0.7",
            &[
                (PD_PREFILL_PORT_ANNOTATION, "8041"),
                (PD_DECODE_PORT_ANNOTATION, "8043"),
            ],
        );
        let info = PodInfo::from_pod(&pod, Some(&create_pair_config())).unwrap();
        assert_eq!(info.pair_ports, Some((8041, 8043)));
        let workers = info.workers(8080, true);
        assert_eq!(workers.len(), 2);
        assert_eq!(workers[0].url, "http://10.0.0.7:8041");
        assert_eq!(workers[0].worker_type.as_deref(), Some("prefill"));
        assert_eq!(workers[0].bootstrap_port, Some(8998));
        assert_eq!(workers[1].url, "http://10.0.0.7:8043");
        assert_eq!(workers[1].worker_type.as_deref(), Some("decode"));
        assert_eq!(workers[1].bootstrap_port, None);
        for worker in &workers {
            assert_eq!(
                worker.labels.get(PD_PAIR_LABEL).map(String::as_str),
                Some("pair-a")
            );
        }
    }

    #[test]
    fn test_half_or_invalid_pair_annotations_refuse_the_pod() {
        for ports in [
            vec![(PD_PREFILL_PORT_ANNOTATION, "8041")],
            vec![(PD_DECODE_PORT_ANNOTATION, "8043")],
            vec![
                (PD_PREFILL_PORT_ANNOTATION, "8041"),
                (PD_DECODE_PORT_ANNOTATION, "8041"),
            ],
            vec![
                (PD_PREFILL_PORT_ANNOTATION, "x"),
                (PD_DECODE_PORT_ANNOTATION, "8043"),
            ],
            vec![
                (PD_PREFILL_PORT_ANNOTATION, "0"),
                (PD_DECODE_PORT_ANNOTATION, "8043"),
            ],
        ] {
            let pod = create_pair_k8s_pod("pair-a", "10.0.0.7", &ports);
            assert!(PodInfo::from_pod(&pod, Some(&create_pair_config())).is_none());
        }
    }

    #[test]
    fn test_pods_without_pair_annotations_keep_upstream_discovery() {
        // PD mode: one worker per pod on the discovery port, typed by selector.
        let pod = create_pd_k8s_pod("decode-pod", "10.0.0.2", "decode", None);
        let info = PodInfo::from_pod(&pod, Some(&create_pd_config())).unwrap();
        assert_eq!(info.pair_ports, None);
        let workers = info.workers(8080, true);
        assert_eq!(workers.len(), 1);
        assert_eq!(workers[0].url, "http://10.0.0.2:8080");
        assert_eq!(workers[0].worker_type.as_deref(), Some("decode"));
        assert!(workers[0].labels.is_empty());

        // Regular mode (--service-discovery --selector): pair annotations
        // mean nothing, the pod is one regular worker.
        let mut config = create_pd_config();
        config.pd_mode = false;
        config.selector = HashMap::from([("app".to_string(), "sglang".to_string())]);
        let pod = create_pair_k8s_pod(
            "pair-a",
            "10.0.0.7",
            &[
                (PD_PREFILL_PORT_ANNOTATION, "8041"),
                (PD_DECODE_PORT_ANNOTATION, "8043"),
            ],
        );
        assert!(PodInfo::should_include(&pod, &config));
        let info = PodInfo::from_pod(&pod, Some(&config)).unwrap();
        assert_eq!(info.pair_ports, None);
        let workers = info.workers(8080, false);
        assert_eq!(workers.len(), 1);
        assert_eq!(workers[0].url, "http://10.0.0.7:8080");
        assert_eq!(workers[0].worker_type, None);
    }

    #[tokio::test]
    async fn test_handle_pair_pod_event_and_deletion() {
        let app_context = create_test_app_context().await;
        let tracked_pods = Arc::new(Mutex::new(HashSet::new()));
        let pod = create_pair_k8s_pod(
            "pair-a",
            "10.0.0.7",
            &[
                (PD_PREFILL_PORT_ANNOTATION, "8041"),
                (PD_DECODE_PORT_ANNOTATION, "8043"),
            ],
        );
        let info = PodInfo::from_pod(&pod, Some(&create_pair_config())).unwrap();
        handle_pod_event(
            &info,
            Arc::clone(&tracked_pods),
            Arc::clone(&app_context),
            8080,
            true,
        )
        .await;
        assert!(tracked_pods.lock().unwrap().contains(&info));
        handle_pod_deletion(
            &info,
            Arc::clone(&tracked_pods),
            Arc::clone(&app_context),
            8080,
            true,
        )
        .await;
        assert!(tracked_pods.lock().unwrap().is_empty());
    }

    #[test]
    fn test_pod_ip_that_is_not_an_ip_address_refuses_the_pod() {
        let long = "1".repeat(10_000);
        for ip in [
            "10.0.0.1:8080",
            "10.0.0.1/v1",
            "10.0.0.1#x",
            "10.0.0.1?x",
            "user@10.0.0.1",
            "worker.example",
            "[fd00::1]",
            "[fd00::1]:8080",
            "fe80::1%eth0",
            "010.0.0.1",
            " 10.0.0.1",
            "",
            long.as_str(),
        ] {
            let pod = create_regular_k8s_pod("worker-0", ip);
            assert!(PodInfo::from_pod(&pod, None).is_none(), "{ip}");
        }
    }

    #[test]
    fn test_pod_ip_that_cannot_be_a_pod_refuses_the_pod() {
        for ip in [
            "0.0.0.0",
            "::",
            "127.0.0.1",
            "127.1.2.3",
            "::1",
            "::ffff:127.0.0.1",
            "169.254.169.254",
            "::ffff:169.254.169.254",
            "fe80::1",
            "224.0.0.1",
            "ff02::1",
            "255.255.255.255",
        ] {
            let pod = create_regular_k8s_pod("worker-0", ip);
            assert!(PodInfo::from_pod(&pod, None).is_none(), "{ip}");
        }
    }

    #[test]
    fn test_worker_urls_bracket_ipv6_pod_addresses() {
        for (ip, url) in [
            ("10.0.0.1", "http://10.0.0.1:8080"),
            ("fd00::7", "http://[fd00::7]:8080"),
        ] {
            let pod = create_regular_k8s_pod("worker-0", ip);
            let workers = PodInfo::from_pod(&pod, None).unwrap().workers(8080, false);
            assert_eq!(workers.len(), 1);
            assert_eq!(workers[0].url, url);
        }

        let pod = create_pair_k8s_pod(
            "pair-a",
            "fd00::7",
            &[
                (PD_PREFILL_PORT_ANNOTATION, "8041"),
                (PD_DECODE_PORT_ANNOTATION, "8043"),
            ],
        );
        let workers = PodInfo::from_pod(&pod, Some(&create_pair_config()))
            .unwrap()
            .workers(8080, true);
        let urls: Vec<&str> = workers.iter().map(|worker| worker.url.as_str()).collect();
        assert_eq!(urls, ["http://[fd00::7]:8041", "http://[fd00::7]:8043"]);
    }

    #[test]
    fn test_pod_at_an_api_server_address_is_refused() {
        let mut config = ServiceDiscoveryConfig::default();
        config.selector = HashMap::from([("app".to_string(), "regular-worker".to_string())]);
        let api_server: Vec<IpAddr> =
            vec!["10.43.0.1".parse().unwrap(), "fd00::1".parse().unwrap()];
        for ip in ["10.43.0.1", "::ffff:10.43.0.1", "fd00::1"] {
            let pod = create_regular_k8s_pod("worker-0", ip);
            assert!(discovered_pod(&pod, &config, &api_server).is_none(), "{ip}");
        }
        let pod = create_regular_k8s_pod("worker-0", "10.43.0.2");
        assert!(discovered_pod(&pod, &config, &api_server).is_some());

        let mut deleted = create_regular_k8s_pod("worker-0", "10.43.0.1");
        deleted.metadata.deletion_timestamp = Some(Time(chrono::Utc::now()));
        assert!(discovered_pod(&deleted, &config, &api_server).is_some());
    }

    #[tokio::test]
    async fn test_api_server_addresses() {
        for (url, want) in [
            ("https://10.43.0.1:6443", "10.43.0.1"),
            ("https://[fd00::1]:6443", "fd00::1"),
            ("https://[::ffff:10.43.0.1]", "10.43.0.1"),
        ] {
            let addresses = api_server_addresses(&url.parse().unwrap()).await.unwrap();
            assert_eq!(addresses, [want.parse::<IpAddr>().unwrap()], "{url}");
        }
        let addresses = api_server_addresses(&"https://localhost:6443".parse().unwrap())
            .await
            .unwrap();
        assert!(!addresses.is_empty());
        assert!(addresses.iter().all(IpAddr::is_loopback), "{addresses:?}");
    }

    #[tokio::test]
    async fn test_api_server_addresses_without_an_address_are_refused() {
        assert!(api_server_addresses(&"/api".parse().unwrap())
            .await
            .is_err());
        assert!(resolved_addresses("kubernetes-api", std::iter::empty()).is_err());
    }

    #[tokio::test]
    async fn test_pin_api_server_dials_the_refused_addresses() {
        for (url, want_port, want_path) in [
            ("https://localhost:6443/base", 6443, "/base"),
            ("https://10.43.0.1", 443, "/"),
            ("https://[fd00::1]:6443/base", 6443, "/base"),
        ] {
            let mut config = kube::Config::new(url.parse().unwrap());
            config.tls_server_name = Some("kubernetes.default.svc".to_string());
            let (configs, addresses) = pin_api_server(config, Duration::ZERO).await.unwrap();

            let dialed: Vec<IpAddr> = configs
                .iter()
                .map(|config| {
                    let host = config.cluster_url.host().unwrap();
                    host.trim_matches(['[', ']']).parse().unwrap()
                })
                .collect();
            assert_eq!(dialed, addresses, "{url}");
            for config in configs {
                assert_eq!(config.cluster_url.port_u16(), Some(want_port), "{url}");
                assert_eq!(config.cluster_url.path(), want_path, "{url}");
                assert_eq!(
                    config.tls_server_name.as_deref(),
                    Some("kubernetes.default.svc")
                );
            }
        }
    }

    /// An API server on 127.0.0.1 that lists `pod` and holds watches open.
    /// Returns its port.
    async fn serve_pod(pod: Pod) -> u16 {
        let list = serde_json::json!({
            "apiVersion": "v1",
            "kind": "PodList",
            "metadata": {"resourceVersion": "1"},
            "items": [pod],
        });
        let app = axum::Router::new().fallback(move |uri: http::Uri| async move {
            if uri.query().is_some_and(|query| query.contains("watch=")) {
                std::future::pending::<()>().await;
            }
            axum::Json(list)
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        port
    }

    #[tokio::test]
    async fn test_discovery_skips_an_unreachable_api_server_address() {
        crate::app_context::install_crypto_provider();
        let port = serve_pod(create_regular_k8s_pod("router-0", "10.0.0.1")).await;
        // Nothing listens on the first address.
        let addresses: Vec<IpAddr> = ["127.0.0.2", "127.0.0.1"]
            .map(|ip| ip.parse().unwrap())
            .into();
        let pods = addresses
            .iter()
            .map(|ip| {
                let url = format!("http://{ip}:{port}").parse().unwrap();
                Api::namespaced(Client::try_from(kube::Config::new(url)).unwrap(), "test")
            })
            .collect();
        let config = ServiceDiscoveryConfig {
            router_selector: HashMap::from([("app".to_string(), "regular-worker".to_string())]),
            ..Default::default()
        };
        let cluster_state = ClusterState::default();

        let discovery = tokio::spawn(start_router_discovery(
            Arc::new(config),
            Arc::new(ApiServer { addresses, pods }),
            cluster_state.clone(),
            9000,
        ));
        let discovered = time::timeout(Duration::from_secs(30), async {
            while !cluster_state.read().contains_key("router-0") {
                time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await;
        discovery.abort();

        assert!(discovered.is_ok(), "the second address was not used");
    }

    #[tokio::test]
    async fn test_pin_api_server_waits_until_the_host_resolves() {
        let config = kube::Config::new("/api".parse().unwrap());
        let pinned = time::timeout(
            Duration::from_millis(500),
            pin_api_server(config, Duration::from_millis(10)),
        )
        .await;
        assert!(
            pinned.is_err(),
            "discovery started without the API server addresses"
        );
    }

    #[test]
    fn test_watchers_share_the_address_checks() {
        let source = include_str!("service_discovery.rs");
        let code = source.split("#[cfg(test)]").next().unwrap();
        assert_eq!(code.matches("PodInfo::from_pod(").count(), 1);
        assert_eq!(code.matches("discovered_pod(&pod, ").count(), 2);
        assert_eq!(code.matches("= watcher(pods, ").count(), 2);
        assert_eq!(
            code.matches("let pods = api_server.reachable_pods().await;")
                .count(),
            2
        );
    }

    #[test]
    fn test_mesh_address_brackets_ipv6_router_addresses() {
        let mut config = ServiceDiscoveryConfig::default();
        config.router_selector = HashMap::from([("app".to_string(), "regular-worker".to_string())]);
        for (ip, port, want) in [
            ("10.0.0.9", None, "10.0.0.9:39527"),
            ("fd00::9", None, "[fd00::9]:39527"),
            ("fd00::9", Some("40000"), "[fd00::9]:40000"),
        ] {
            let mut pod = create_regular_k8s_pod("router-0", ip);
            if let Some(port) = port {
                pod.metadata.annotations = Some(std::collections::BTreeMap::from([(
                    config.router_mesh_port_annotation.clone(),
                    port.to_string(),
                )]));
            }
            let pod_info = PodInfo::from_pod(&pod, Some(&config)).unwrap();
            assert!(pod_info.is_router);
            assert_eq!(pod_info.mesh_address(39527), want);
        }
    }

    #[tokio::test]
    async fn test_handle_pd_pod_event_prefill_pod() {
        let app_context = create_test_app_context().await;
        let tracked_pods = Arc::new(Mutex::new(HashSet::new()));
        let pod_info = PodInfo {
            name: "prefill-pod".into(),
            ip: "1.2.3.4".parse().unwrap(),
            status: "Running".into(),
            is_ready: true,
            pod_type: Some(PodType::Prefill),
            bootstrap_port: Some(8081),
            is_router: false,
            mesh_port: None,
            pair_ports: None,
        };
        let port = 8080u16;

        handle_pod_event(
            &pod_info,
            Arc::clone(&tracked_pods),
            Arc::clone(&app_context),
            port,
            true, // pd_mode = true for PD pod
        )
        .await;

        // With fully async control plane, pod is tracked and job is queued
        // Worker registration and validation happen in background job
        assert!(tracked_pods.lock().unwrap().contains(&pod_info));

        // Note: In tests with uninitialized queue, background jobs don't process
        // Worker won't appear in registry until background job runs (in production)
    }

    #[tokio::test]
    async fn test_handle_pd_pod_event_decode_pod() {
        let app_context = create_test_app_context().await;
        let tracked_pods = Arc::new(Mutex::new(HashSet::new()));
        let pod_info = PodInfo {
            name: "decode-pod".into(),
            ip: "1.2.3.5".parse().unwrap(),
            status: "Running".into(),
            is_ready: true,
            pod_type: Some(PodType::Decode),
            bootstrap_port: None,
            is_router: false,
            mesh_port: None,
            pair_ports: None,
        };
        let port = 8080u16;

        handle_pod_event(
            &pod_info,
            Arc::clone(&tracked_pods),
            Arc::clone(&app_context),
            port,
            true, // pd_mode = true for PD pod
        )
        .await;

        // With fully async control plane, pod is tracked and job is queued
        // Worker registration and validation happen in background job
        assert!(tracked_pods.lock().unwrap().contains(&pod_info));

        // Note: In tests with uninitialized queue, background jobs don't process
        // Worker won't appear in registry until background job runs (in production)
    }

    #[tokio::test]
    async fn test_handle_pd_pod_deletion_tracked_pod() {
        let app_context = create_test_app_context().await;
        let tracked_pods = Arc::new(Mutex::new(HashSet::new()));
        let pod_info = PodInfo {
            name: "test-pod".into(),
            ip: "1.2.3.4".parse().unwrap(),
            status: "Running".into(),
            is_ready: true,
            pod_type: Some(PodType::Prefill),
            bootstrap_port: Some(8081),
            is_router: false,
            mesh_port: None,
            pair_ports: None,
        };

        // Add pod to tracked set first
        {
            let mut tracked = tracked_pods.lock().unwrap();
            tracked.insert(pod_info.clone());
        }

        let port = 8080u16;

        handle_pod_deletion(
            &pod_info,
            Arc::clone(&tracked_pods),
            Arc::clone(&app_context),
            port,
            false,
        )
        .await;

        // Pod should be removed from tracking
        assert!(!tracked_pods.lock().unwrap().contains(&pod_info));
    }

    #[tokio::test]
    async fn test_handle_pd_pod_deletion_untracked_pod() {
        let app_context = create_test_app_context().await;
        let tracked_pods = Arc::new(Mutex::new(HashSet::new()));
        let pod_info = PodInfo {
            name: "untracked-pod".into(),
            ip: "1.2.3.4".parse().unwrap(),
            status: "Running".into(),
            is_ready: true,
            pod_type: Some(PodType::Decode),
            bootstrap_port: None,
            is_router: false,
            mesh_port: None,
            pair_ports: None,
        };
        let port = 8080u16;

        // Don't add pod to tracked set

        handle_pod_deletion(
            &pod_info,
            Arc::clone(&tracked_pods),
            Arc::clone(&app_context),
            port,
            false,
        )
        .await;

        // Tracked set should remain empty
        assert!(tracked_pods.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_unified_handler_regular_mode() {
        let app_context = create_test_app_context().await;
        let tracked_pods = Arc::new(Mutex::new(HashSet::new()));
        let pod_info = PodInfo {
            name: "regular-pod".into(),
            ip: "1.2.3.4".parse().unwrap(),
            status: "Running".into(),
            is_ready: true,
            pod_type: Some(PodType::Regular),
            bootstrap_port: None,
            is_router: false,
            mesh_port: None,
            pair_ports: None,
        };
        let port = 8080u16;

        handle_pod_event(
            &pod_info,
            Arc::clone(&tracked_pods),
            Arc::clone(&app_context),
            port,
            false, // pd_mode = false
        )
        .await;

        // With fully async control plane, pod is tracked and job is queued
        // In regular mode (pd_mode=false), worker_type defaults to Regular
        // Worker registration and validation happen in background job
        assert!(tracked_pods.lock().unwrap().contains(&pod_info));

        // Note: In tests with uninitialized queue, background jobs don't process
        // Worker won't appear in registry until background job runs (in production)
    }

    #[tokio::test]
    async fn test_unified_handler_pd_mode_with_prefill() {
        let app_context = create_test_app_context().await;
        let tracked_pods = Arc::new(Mutex::new(HashSet::new()));
        let pod_info = PodInfo {
            name: "prefill-pod".into(),
            ip: "1.2.3.4".parse().unwrap(),
            status: "Running".into(),
            is_ready: true,
            pod_type: Some(PodType::Prefill),
            bootstrap_port: Some(8081),
            is_router: false,
            mesh_port: None,
            pair_ports: None,
        };
        let port = 8080u16;

        handle_pod_event(
            &pod_info,
            Arc::clone(&tracked_pods),
            Arc::clone(&app_context),
            port,
            true, // pd_mode = true
        )
        .await;

        // With fully async control plane, pod is tracked and job is queued
        // Worker registration and validation happen in background job
        assert!(tracked_pods.lock().unwrap().contains(&pod_info));

        // Note: In tests with uninitialized queue, background jobs don't process
        // Worker won't appear in registry until background job runs (in production)
    }

    #[tokio::test]
    async fn test_unified_handler_deletion_with_pd_mode() {
        let app_context = create_test_app_context().await;
        let tracked_pods = Arc::new(Mutex::new(HashSet::new()));
        let pod_info = PodInfo {
            name: "decode-pod".into(),
            ip: "1.2.3.4".parse().unwrap(),
            status: "Running".into(),
            is_ready: true,
            pod_type: Some(PodType::Decode),
            bootstrap_port: None,
            is_router: false,
            mesh_port: None,
            pair_ports: None,
        };

        // Add pod to tracked set first
        {
            let mut tracked = tracked_pods.lock().unwrap();
            tracked.insert(pod_info.clone());
        }

        let port = 8080u16;

        handle_pod_deletion(
            &pod_info,
            Arc::clone(&tracked_pods),
            Arc::clone(&app_context),
            port,
            false,
        )
        .await;

        // Pod should be removed from tracking
        assert!(!tracked_pods.lock().unwrap().contains(&pod_info));
    }

    #[test]
    fn test_should_include_mixed_pd_igw_regular_pod_included() {
        let mut regular_selector = HashMap::new();
        regular_selector.insert("app".to_string(), "regular-worker".to_string());

        let mut prefill_selector = HashMap::new();
        prefill_selector.insert("app".to_string(), "sglang".to_string());
        prefill_selector.insert("component".to_string(), "prefill".to_string());

        let mut decode_selector = HashMap::new();
        decode_selector.insert("app".to_string(), "sglang".to_string());
        decode_selector.insert("component".to_string(), "decode".to_string());

        let config = ServiceDiscoveryConfig {
            enabled: true,
            selector: regular_selector,
            check_interval: Duration::from_secs(60),
            port: 8080,
            namespace: None,
            pd_mode: true,
            prefill_selector,
            decode_selector,
            bootstrap_port_annotation: "sglang.ai/bootstrap-port".to_string(),
            router_selector: HashMap::new(),
            router_mesh_port_annotation: "sglang.ai/ha-port".to_string(),
            igw_mode: true,
        };

        let regular_pod = create_regular_k8s_pod("regular-pod", "10.0.1.1");
        assert!(PodInfo::should_include(&regular_pod, &config));

        let pod_info = PodInfo::from_pod(&regular_pod, Some(&config)).unwrap();
        assert_eq!(pod_info.pod_type, Some(PodType::Regular));
    }

    #[test]
    fn test_should_include_mixed_pd_no_igw_regular_pod_excluded() {
        let mut regular_selector = HashMap::new();
        regular_selector.insert("app".to_string(), "regular-worker".to_string());

        let mut prefill_selector = HashMap::new();
        prefill_selector.insert("app".to_string(), "sglang".to_string());
        prefill_selector.insert("component".to_string(), "prefill".to_string());

        let mut decode_selector = HashMap::new();
        decode_selector.insert("app".to_string(), "sglang".to_string());
        decode_selector.insert("component".to_string(), "decode".to_string());

        let config = ServiceDiscoveryConfig {
            enabled: true,
            selector: regular_selector,
            check_interval: Duration::from_secs(60),
            port: 8080,
            namespace: None,
            pd_mode: true,
            prefill_selector,
            decode_selector,
            bootstrap_port_annotation: "sglang.ai/bootstrap-port".to_string(),
            router_selector: HashMap::new(),
            router_mesh_port_annotation: "sglang.ai/ha-port".to_string(),
            igw_mode: false,
        };

        let regular_pod = create_regular_k8s_pod("regular-pod", "10.0.1.1");
        assert!(!PodInfo::should_include(&regular_pod, &config));
    }
}
