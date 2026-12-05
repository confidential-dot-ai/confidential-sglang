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

## Launcher: router memory gauges

`private_router.py` serves the router's metrics endpoint itself and adds
`ci_router_memory_current_bytes` and `ci_router_memory_peak_bytes` from the
container's cgroup (`memory.current`, `memory.peak`). The router's exporter
moves to a loopback port; the chart's arguments and scrape target stay the
same. confidential-inference's validation reads the router's peak memory from
it (its `load/not-automated` check had no series for it).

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
