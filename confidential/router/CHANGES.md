# Router changes (for docs/confidential-changes.md)

Compared with confidential-inference's `images/sglang-router` (upstream
a7fd2e1 + 7 patches), the fork's `main` already had worker-withdrawal,
admission-caps and pd-router (the DeepSeek-V4.1 stack's own router commits).
It lacked four:

- `http-no-tokenizer`: ported. An HTTP worker gets no router tokenizer, so the
  router (no egress) never tries to fetch the worker's model from the Hub.
- `client-errors` (public #328): ported with its tests. A worker's 4xx (not
  408) does not count against the regular router's circuit breaker, so a
  few bad requests cannot eject every worker. A 429 (the worker shedding
  load) is also not retried: it reaches the client with the worker's
  `Retry-After`. One exception: a PD pair with several prefills retries a
  prefill's 429 on another available prefill that has not refused the request,
  one try per prefill, within `--retry-max-retries` attempts in all (1 means
  no retry).
- `private-errors`: ported. PD request errors log fixed `ci_event` names,
  roles and status numbers; no error bodies, body previews, URLs or error
  text. The fork's extra decode-gate preparation path got the same treatment.
  `confidential/tests/router/test_recipe.py` checks that every `ci_event` in
  the Rust source is one `private_router.py` forwards.
- `pd-pairs`: replaced. The public `CI_ROUTER_PD_PAIRS` env (exactly two
  fixed URL pairs) is gone. In PD mode with `--service-discovery`, a pod with
  the `sglang.ai/prefill-port` and `sglang.ai/decode-port` annotations is one
  pair: discovery registers both workers on the pod IP with the label
  `pd_pair=<pod name>`, and the PD router never crosses pairs (a paired
  prefill is selectable only while its own decode is available; decode is
  always the prefill's peer, also on the decode-gate path). Half or invalid
  annotations refuse the pod. Pods without them, and regular-mode
  `--service-discovery --selector`, behave as upstream. Unit tests in
  `pd_router.rs` (`pair_selection_tests`) and `service_discovery.rs`.

Build inputs:

- `sgl-model-gateway/Cargo.lock` is now committed (upstream ignores it):
  seeded from the public image's lock, plus the crates this fork added
  (`notify`), with `notify-types` held at 2.2.0 because 2.3.x needs Rust 1.91
  and the toolchain is 1.90 (`rust-toolchain.toml`).
- `confidential/router/`: the image (Rust 1.90.0 build image and Python
  runtime by digest, Debian snapshot apt, maturin by hash, `--locked`,
  canonicalized wheel, hashed `requirements.lock`, no bytecode, uid 1001,
  `ci-sglang-router` entrypoint), its `check-image.sh`, and
  `run_router_tests.sh` (Rust lib + reliability tests in the build image with
  protoc and redis-server from the same snapshot).
- Moved from the public repo: `private_router.py`, `canonicalize_wheel.py`,
  `requirements.{in,lock}` (unchanged), and
  `tests/images/sglang-router/test_private_router.py` (now
  `confidential/tests/router/`). Not moved: `smoke_alias.py` (drives
  `CI_ROUTER_PD_PAIRS`, which no longer exists) and the public `test_recipe.py`
  (checks patch files, replaced by the new `test_recipe.py`).

## Service discovery without a kubeconfig

New: `service_discovery.rs` builds its client from four `CI_ROUTER_KUBE_*`
values instead of `Client::try_default()`, as confidential-inference's
`explicit-kube-config.patch` does. See `README.md`, "Kubernetes client".
Upstream's `sgl-model-gateway/e2e_test/k8s_integration` manifests do not set
the values, so their discovery tests fail; this fork does not run them.

## A prefill's 429 keeps a conversation on its prefill (`--prefill-busy-keep-affinity`)

The PD router retries a prefill's 429 on another prefill of the pair (see
above). With the manual policy a conversation's routing key stays pinned to
the refusing prefill, so the retried turn prefilled cold on the other one and
the next turn went back to a prefill that never saw it. Under load each refusal
cost a cold re-prefill, which caused more refusals. With
`--prefill-busy-keep-affinity` a 429 for a key that already ran on the refusing
prefill reaches the client, and a rescued request's key moves to the prefill
that ran it. `smg_pd_prefill_refused_total{outcome}` counts retried,
kept_affinity and rescued. Off by default. Tests: `policies/manual.rs`,
`tests/reliability/upstream_cancel_test.rs`.

## A configured worker is registered however late it starts

A worker named in the router's own configuration (`--prefill`, `--decode`,
`--worker-urls`) is looked for only once, when the router starts. Upstream
gives up after a number of tries derived from `--worker-startup-timeout-secs`;
the router then stays not ready while its liveness check passes, so nothing
restarts it. `job_queue.rs` now starts the registration again until it
succeeds. A worker added by discovery or by the API keeps the limit, also when
the configuration names it too, because it can be gone for good.
Test: `tests/routing/late_worker_test.rs`.

## `/health_generate` of a PD router needs a prefill and a decode

Upstream's router manager answers 200 once any worker is healthy. A router in
front of several PD routers checks them with this endpoint, so it counted a pair
with only a prefill up as healthy and sent it requests, which all failed. It now
answers 503 until a prefill and a decode are healthy, as `/readiness` does.
They must be ones the PD router would pair: the same `pd_pair` label (or both
unlabeled) and, with `--service-discovery` (IGW), the same model.
Test: `tests/routing/half_started_pair_test.rs`.

## Launcher: router memory gauges

`private_router.py` serves the router's metrics endpoint itself and adds
`ci_router_memory_current_bytes` and `ci_router_memory_peak_bytes` from the
container's cgroup (`memory.current`, `memory.peak`). The router's exporter
moves to a loopback port; the chart's arguments and scrape target stay the
same. confidential-inference's validation reads the router's peak memory from
it (its `load/not-automated` check had no series for it).

## MCP client compiled out

The MCP client (`smg-mcp`, `rmcp`) is behind the cargo feature `mcp`, off by
default, so the router image does not contain rmcp 0.8.5.
The chart passes no `--mcp-config-path` and routes HTTP workers, whose
`/v1/responses` never calls MCP. Without the feature, `--mcp-config-path`
fails the router's start, and gRPC and OpenAI-backend requests with MCP tools
get no MCP tools. Upgrading needs smg-mcp 2.3.7 (rmcp 3.9, reqwest 0.13), a
major API change. `Cargo.lock` still lists rmcp as an optional dependency;
`cargo tree -i rmcp` on the router wheel's build finds no package.
`run_router_tests.sh` also runs the MCP reliability tests with `--features mcp`.

## Build: WASM middleware compiled out

`wasmtime` and `smg-wasm` are optional behind a non-default `wasm` feature
(`sgl-model-gateway/Cargo.toml`, forwarded by `bindings/python/Cargo.toml`),
and the image does not enable it: the chart never passes `--enable-wasm`. A
router built without the feature refuses `--enable-wasm` at startup and has no
`/wasm` admin routes. Other build recipes (`docker/Dockerfile*`, the Makefile)
also build without it; WASM needs `--features wasm`. `Cargo.lock` still lists
the optional crates; the wheel does not link them. `run_router_tests.sh`
compiles and tests the feature-on build.

## rustls: aws-lc-rs, X25519MLKEM768 first

The rustls provider is aws-lc-rs with `prefer-post-quantum`, not ring (no
ML-KEM). It is installed before the Kubernetes client of
`--service-discovery`, the TLS listener and the worker TLS client are built.
reqwest clients without a CA or client certificate (the worker client, the
health checks in `core/worker.rs`, the metadata discovery in
`discover_metadata.rs`) use native-tls on the vendored OpenSSL 3.6 instead,
which also sends an X25519MLKEM768 key share first. Unit tests
`post_quantum_tls` in `app_context.rs` and
`health_check_client_offers_x25519mlkem768_first` in `core/worker.rs`.
To confirm a deployment, capture the router pod's traffic to the API server
and check that the ServerHello's key share group is X25519MLKEM768 (0x11ec);
the API server must be built with Go 1.24 or later.

In the recipes confidential-inference pins (`qwen35-0.8b-1xb200`,
`deepseek-v41-flash-262k-4xb200`), that Kubernetes API link is the router's
only TLS link: discovery registers workers as `http://<pod IP>:<port>`, so
router-to-worker traffic is plain HTTP inside the pod network. The tests
cover HTTPS worker setups those recipes do not use: `post_quantum_tls` in
`app_context.rs` (`worker_client_negotiates_x25519mlkem768`) covers the rustls
worker client, and `plain_worker_client_offers_x25519mlkem768_first` and
`health_check_client_offers_x25519mlkem768_first` cover the native-tls
clients. Registration to an `https://` worker URL has no end-to-end test,
because the pinned recipes register `http://` workers. ring stays linked
through other crates (reqwest, kube-client), but it is no longer the
installed rustls provider.
