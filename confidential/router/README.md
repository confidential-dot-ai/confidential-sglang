# Router image

`ghcr.io/confidential-dot-ai/confidential-sglang/router`: this checkout's
SGLang router (`sgl-model-gateway/`, Python package `sglang_router`) in a
slim Python image. It holds no CUDA and no engine. The `sglang_router` wheel
is not built here: it is pulled by digest through the `ROUTER_WHEEL` build arg
from the shared wheel image (`confidential/base/router-wheel.Dockerfile`), the
same wheel the engine image installs, where the DeepSeek-V4.1 launcher runs the
router inside the pair pod.

| File | What it is |
| --- | --- |
| `Dockerfile` | The image. Context: the repository root. Build args `SOURCE_REVISION` (40-hex commit), `SOURCE_DATE_EPOCH` (commit time) and `ROUTER_WHEEL` (the shared wheel image by digest) |
| `Dockerfile.dockerignore` | Keeps only `confidential/router` in the context |
| `requirements.lock` | The runtime Python dependencies of `sglang_router`, every file by SHA-256 (from `requirements.in`) |
| `canonicalize_wheel.py` | A wheel input of the shared wheel image (`confidential/base/router-wheel.Dockerfile`), not part of the router image build: it sorts the wheel's entries there so two wheel builds match. The router image only pulls the finished wheel by digest. |
| `private_router.py` | `/usr/local/bin/ci-sglang-router`, the entrypoint (below) |
| `check-image.sh` | Checks a built image: uid 1001, read-only root, launcher present, no CUDA/torch, size |
| `run_router_tests.sh` | Runs the Rust tests (`cargo test --locked --lib` and `--test reliability_tests`, then `--lib` and `--test wasm_test` with the `wasm` feature). It reads only the Rust build image and `DEBIAN_SNAPSHOT` from the shared wheel's `FROM ... AS build` stage (`confidential/base/router-wheel.Dockerfile`); it does not build or use the wheel image. |

Pins: the Python runtime image by digest, its Debian packages upgraded from one
`snapshot.debian.org` timestamp (`RUNTIME_DEBIAN_SNAPSHOT`), Python wheels by
SHA-256, and the `sglang_router` wheel by digest (`ROUTER_WHEEL`). The wheel's
own pins (the Rust 1.90.0 build image by digest, Debian packages by one
`snapshot.debian.org` timestamp `DEBIAN_SNAPSHOT`, crates by
`sgl-model-gateway/Cargo.lock` with `--locked`, maturin by version and SHA-256)
live in the shared wheel image (`confidential/base/router-wheel.Dockerfile`).
`SOURCE_DATE_EPOCH` sets the router image's build time (the commit time); the
prebuilt wheel inside it was built with its own pinned epoch from
`confidential/base/router-wheel.digest`. Build with BuildKit
`rewrite-timestamp=true`; two clean builds give the same digest.

Run:

```sh
python3 /usr/local/bin/ci-sglang-router ARGS     # what the chart runs (private output)
python3 -m sglang_router.launch_router ARGS       # the router itself
```

`ci-sglang-router` starts `python3 -m sglang_router.launch_router ARGS
--log-level warn --json-log`, reads the child's output in memory, and writes
only reviewed JSON records (fixed event names, role, HTTP status, exit code)
to stdout. It refuses `--log-dir`, `--enable-trace` and
`--otlp-traces-endpoint`.

It also serves the router's metrics endpoint (`--prometheus-host` and
`--prometheus-port`, default `0.0.0.0:29000`): the router's exporter runs on
a loopback port, and `GET /metrics` answers with the router's metrics
followed by two unlabeled gauges of the container's own cgroup (cgroup v2):

| Metric | Source | Meaning |
| --- | --- | --- |
| `ci_router_memory_current_bytes` | `/sys/fs/cgroup/memory.current` | The container's memory use now |
| `ci_router_memory_peak_bytes` | `/sys/fs/cgroup/memory.peak` | The most the container used since it started |

A file that cannot be read leaves its gauge out. If the launcher cannot
listen on the metrics address, the router listens there itself, as before,
without the gauges. The listener never logs a request and resolves no name.

## Changes to upstream's router

Upstream base: the fork's `main` (upstream `314bce7` plus this repository's
router commits). In this fork:

- Worker withdrawal, model routes, admission caps, the PD relay changes and
  a reproducible build time (`SOURCE_DATE_EPOCH`) came with the
  DeepSeek-V4.1 stack.
- An HTTP worker gets no router tokenizer: the router would otherwise load the
  worker's model path, which is not in its filesystem, from the Hub.
- The regular router does not count a worker's 4xx as a worker failure (408
  still counts: the worker is slow). A refused bad request must not open
  every worker's circuit breaker. A 429 is the worker shedding load: it is
  not retried and reaches the client with the worker's `Retry-After`. A PD
  router with several prefills first tries another available prefill that
  has not refused the request, one try per prefill, within
  `--retry-max-retries` attempts in all.
- PD request errors log fixed event names (`ci_event`), roles and status
  numbers, never worker error bodies, URLs or error text.
- Discovered prefill/decode pairs (below).
- Service discovery builds its Kubernetes client from four pinned values,
  without a kubeconfig (below).
- rustls uses the aws-lc-rs provider, not ring, with X25519MLKEM768 as the
  first key exchange group: the Kubernetes API client of
  `--service-discovery`, the TLS listener, and the worker client when a CA or
  client certificate is set. Without those, the worker client uses
  native-tls, which in the image is the vendored OpenSSL 3.6 and also prefers
  X25519MLKEM768.

## Prefill/decode pairs from discovery

In prefill/decode mode with `--service-discovery`, a pod that carries both
annotations

```yaml
metadata:
  annotations:
    sglang.ai/prefill-port: "8041"
    sglang.ai/decode-port: "8043"
```

and matches `--prefill-selector` or `--decode-selector` (the paired layout
gives one label set to both) is one pair. Discovery registers its prefill
worker at `http://<pod IP>:<prefill-port>` (with the
`sglang.ai/bootstrap-port` annotation, as upstream) and its decode worker at
`http://<pod IP>:<decode-port>`, both with the worker label
`pd_pair=<pod name>`. The PD router then:

- selects a paired prefill only while its own decode worker is available;
- sends the request's decode leg only to that prefill's decode worker, also
  when decode is dispatched later (the decode gate);
- never gives an unpaired prefill a paired decode, or the reverse.

A pod with only one of the two annotations, the same port twice, or a port
that is not a number from 1 to 65535 is not registered at all (fail closed).
Pods without the annotations keep upstream discovery: one worker on
`--service-discovery-port`, typed by the selector it matches. In regular mode
(`--service-discovery --selector ...`) the annotations mean nothing.

A worker added through `POST /workers` with `labels: {"pd_pair": "<name>"}`
pairs the same way. This replaces the public image's `CI_ROUTER_PD_PAIRS`
environment value (exactly two fixed URL pairs).

## Kubernetes client

With `--service-discovery`, the router builds its Kubernetes API client from
these environment values only:

| Variable | Value |
| --- | --- |
| `CI_ROUTER_KUBE_API_SERVER` | The API server URL; it must be `https` |
| `CI_ROUTER_KUBE_TLS_SERVER_NAME` | The name the API server certificate must hold |
| `CI_ROUTER_KUBE_CA_FILE` | A PEM file of the CA certificates the router trusts for the API server, and no others |
| `CI_ROUTER_KUBE_TOKEN_FILE` | The bearer token file |

The namespace is `--service-discovery-namespace`, as before.
`ci-sglang-router` passes its environment to the router unchanged.

The router does not read a kubeconfig: not `KUBECONFIG`, not
`~/.kube/config`, not the in-cluster service account files, and not the
client's `KUBE_RS_DEBUG_*` overrides. A kubeconfig can name a command that
the Kubernetes client runs to get credentials (`users[].user.exec`, or the
`gcp` auth provider's `cmd-path`); this is documented Kubernetes behaviour,
and the client library has no option to turn it off. A router that read a
kubeconfig would therefore run any command that a file it can read, or an
environment value naming such a file, tells it to. Building the client from
four values leaves no such path. A unit test in `service_discovery.rs` starts
discovery with `KUBECONFIG` naming a file that is not a kubeconfig, which the
default loader would fail on; `confidential/tests/router/test_recipe.py`
fails if `sgl-model-gateway/src` calls the client's kubeconfig or default
loaders.

The client re-reads the token file about once a minute, so a projected
service account token that the kubelet rotates keeps working. The token file
must exist when the router starts.

If a value is missing or invalid, the router logs the error and runs without
discovery, so it has no workers. Discovery does not retry. A router without
`--service-discovery`, such as the prefill/decode router of a pair, reads
none of these values.

The CA and token files come from a volume that the cluster supplies, so the
TLS check proves only that the router talks to the API server the cluster
chose. The API server stays outside the trust boundary.
