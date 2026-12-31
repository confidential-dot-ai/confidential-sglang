# Confidential changes to this fork

This file lists every change made to confidential-sglang for the
confidential-inference images, and why. Entries are appended, oldest first. Detailed provenance
(source commits, SHA-256 of each moved file, policy reviews) is in the notes
it links to.

## 2026-11-20: one engine image, one router image, reproducible CI

Goal: confidential-inference deploys images built from this repository only,
reproducibly, with the FlashInfer prebuilt kernels. A staging deploy failed
because the public repo's own engine image had no prebuilt kernels: the first
top-k request JIT-compiled the sampling module for ~67 s and the liveness
probe killed the workers. Daniyal's hand-built images had the kernels but were
tagged `:latest`, not reproducible, and installed the FlashInfer wheels
without hashes. The public repo's `images/sglang-confidential/` and
`images/sglang-router/` will be deleted; everything they guaranteed is here.

### Merged Daniyal's stack onto `main`

- PRs #1 (`dsv41-release`), #2 (`dsv41-readiness`), #3 (`recipe-qwen35-0.8b`),
  #5 (`dsv41-pair-progress`), #4 (`recipe-dsv41-flash`), #7 (`cluster-stress`)
  merged bottom-up with merge commits (no conflicts); `main` was
  `314bce7cf` (upstream), now holds the whole stack. #6 had already merged into
  `dsv41-release`. GitHub's stacked PRs refused a base change, so the base
  branches (`dsv41-release`, `dsv41-readiness`, `dsv41-pair-progress`) were
  fast-forwarded to the merged `main`, which closed each PR as merged. No
  force-push.
- Why: `main` is the source of the images; one branch, one image per commit.

### Removed upstream's GitHub workflows

- All 122 files of upstream `.github/workflows/` are deleted; only `images.yml`
  is ours. Why: with Actions enabled on the fork they would run upstream's CI
  (nightly GPU jobs, bots, PR bots) here. The upstream sync never takes them
  back (below).

### Upstream sync (confidential-sglang-sync)

- `sync.sh` no longer replays `main..dsv41-release` onto upstream (our `main`
  is not an upstream commit any more, so the old script stops at its first
  check and pushes nothing). It now fast-forwards the `upstream` branch to
  upstream `main` (a plain mirror), and writes `upstream-nightly` = the merge
  of the newest cleanly merging upstream commit into our `main`
  (`upstream-nightly-staging` = that upstream commit). It never writes
  `main`. Our `.github/workflows` are kept as they are in the merge, so
  upstream workflow changes never conflict. A real conflict fails the run and
  names the commit and paths. Dry run on 2026-11-20: upstream head
  `741d14cec`, clean up to `df4ec2e07`, blocked by `e11c9583e` in
  `python/sglang/srt/speculative/dspark_components/dspark_config.py`.
- The workstation timer runs `run-local.sh` from its own checkout of
  confidential-sglang-sync: pull it to pick up the new `sync.sh`.

### Engine image (`confidential/engine/`)

`ghcr.io/confidential-dot-ai/confidential-sglang/engine`, one per `main`
commit, tagged `sha-<commit>`. See `confidential/engine/README.md`.

- Folds in Daniyal's `dsv41-pd` environment
  (`recipes/deepseek-v41/container/Dockerfile`, now deleted with its `build.sh`
  and unhashed `requirements.lock`). Same CUDA 13.0.3 devel base, now by
  digest; same apt packages, now from `snapshot.ubuntu.com` `20261104T000000Z`;
  same Python versions, now `requirements.lock` with the SHA-256 of every
  PyPI file (`requirements.in` + `lock.sh`). Added only the build tools the
  editable install needs (`setuptools-scm`, `vcs-versioning`, `wheel`).
- FlashInfer 0.7.3 prebuilt kernels by URL + SHA-256 (`flashinfer-cubin`,
  `flashinfer-jit-cache`, `-sm100a`, `-sm103a`; GitHub release assets, hashes
  from flashinfer.ai's index). The build asserts both providers have
  `jit_cache/sampling/sampling.so`. Why: the 67 s JIT compile above.
- The PyPI `sglang-router` 0.3.2 is no longer in the environment: the image
  builds this checkout's router wheel (the router image's `router-wheel`
  stage, pasted verbatim) because the DeepSeek-V4.1 launcher runs the router
  inside the pod.
- This checkout's SGLang (`python/`), editable at `/opt/sglang/python`,
  hardened at build time with `harden_http.py --variant pd`, `harden_media.py`
  and `harden_dist.py` (`confidential/helpers/CHANGES.md` has the reviews).
- Both recipes, whole (`recipes/deepseek-v41` with its loadtest, so the stress
  suite runs from the image; `recipes/qwen35-0.8b`).
- Helpers: `wait-for-model`, `fetch-model`, `sglang-pair` (+
  `pair_diagnostics.py`, `private_log_sink.py`), `dcgm-exporter` with its
  counters; the CPU simulator at `/opt/confidential-inference/sglang-simulator`
  (the public chart's simulator mode).
- Launch plans of every DeepSeek-V4.1 layout at
  `/opt/sglang/layouts/<layout>.json` (below).
- uid 1001, `HOME=/tmp`, `/opt` not writable by the runtime user, no
  `ENTRYPOINT`/`CMD` (the CUDA base's entrypoint is cleared): the public chart
  runs `/usr/local/bin/wait-for-model ... -- python3 -m sglang.launch_server ...`.
- No bytecode is compiled into the image (Daniyal's chart image ran
  `compileall`). Why: a `.pyc` records its source mtime and marshal output is
  not guaranteed stable, which would break the two-build digest match. Cost:
  SGLang is compiled in memory at each process start.
- Replaced Daniyal's hand-built `recipes/deepseek-v41/chart/` and
  `recipes/qwen35-0.8b/container/` images (Dockerfiles, `build.sh`, vendored
  helper copies); their READMEs point at the engine image.
- The DeepSeek-V4.1 docker recipe (`compose.yaml`, `*.env`) now runs the
  engine image by digest (`DSV41_IMAGE` must be set), with the recipe's
  entrypoint and root user set in compose.

### Helpers moved from confidential-inference (`confidential/helpers/`)

- `wait_for_model.py` (public `main` `0d27717`: structured log events #315,
  refused logging settings #316, `jit_compile` watcher #334), `fetch_model.py`,
  `dcgm-counters.csv` unchanged; `harden_http.py`, `harden_media.py`,
  `harden_dist.py` re-pinned/ported to this fork's source; their tests in
  `confidential/tests/helpers/` (183 pass). They live only here now. Details,
  hashes and the policy reviews: `confidential/helpers/CHANGES.md`.

### Launch plans (`confidential/layouts/`)

- `build_layouts.py` runs `launch.py --dry-run` for each
  `recipes/deepseek-v41/container/*.env` (`dsv41`, `dsv41-262k`,
  `dsv41-b200-1m`, `dsv41-b300-1m`, `dsv41-b300-1m-ced`) with container paths
  (model `/mnt/c8s-data/models/deepseek-v41-flash`, `/opt/dsv41/bin/python`,
  `/opt/sglang`), deterministic output. Schema in
  `confidential/layouts/README.md`. `launch.py` gained `--install-root` and
  `--source-revision` (defaults unchanged). Details:
  `confidential/layouts/CHANGES.md`.

### Stress suite profiles

- `cluster_stress.py --profile qwen-short` (1-GPU Qwen3.5-0.8B staging:
  functional, needles to 240K tokens within Qwen's 262144 context, overload,
  5-minute soak) and `--profile dsv41-full` (the full DeepSeek suite). How to
  run from the engine image: `recipes/deepseek-v41/loadtest/CLUSTER-STRESS.md`.

### Router (`sgl-model-gateway/`, `confidential/router/`)

`ghcr.io/confidential-dot-ai/confidential-sglang/router`: this checkout's
`sgl-model-gateway` as a maturin wheel in a slim Python image (no CUDA),
`python3 -m sglang_router.launch_router` and `/usr/local/bin/ci-sglang-router`
(the public chart's private launcher). Details: `confidential/router/CHANGES.md`.

- Ported from the public patches: `http-no-tokenizer`, `client-errors` (a
  worker 4xx is not a worker fault, with tests), `private-errors` (fixed event
  names, no error text or URLs in logs). `worker-withdrawal`,
  `admission-caps`, `pd-router` were already in the stack.
- Replaced `pd-pairs` (fixed `CI_ROUTER_PD_PAIRS`, exactly two pairs) with
  discovery-based pairing: in PD mode with `--service-discovery`, a pod's
  prefill and decode ports form one pair and the router never crosses pairs.
  Regular `--service-discovery --selector` is unchanged.
- `sgl-model-gateway/Cargo.lock` is committed; builds use `--locked`.

### CI (`.github/workflows/images.yml`, `confidential/ci/`)

- Builds each image twice, clean, on two fresh runners (pinned BuildKit,
  `SOURCE_DATE_EPOCH` = commit time, `rewrite-timestamp=true`, no provenance
  or SBOM), compares the digests, runs `check-image.sh` on build #1, runs the
  CPU tests and the router's `cargo test --lib` / `--test reliability_tests`,
  then pushes build #1's bytes by digest, tagged `sha-<commit>`, and writes
  the release record `images-<12 hex>.json` to the GitHub release
  `images-<12 hex>` (`confidential/ci/release_record.py`, schema in its
  docstring). Modeled on confidential-inference's `release-images.yml`.
- Each build also uploads a per-file listing of its image
  (`confidential/ci/oci_listing.py`: path, mode, owner, mtime, SHA-256), so a
  digest mismatch can be diffed. The first engine builds differed only in
  uv's `uv_cache.json` (an install-time ctime) in the router wheel's
  dist-info; it is removed like the SGLang one. With that, the two clean
  engine builds match (run 44708494033 of confidential-sglang-ci).
- Build #1 of each image also runs `check-image.sh`, on its own runner, after
  removing the builder's state to free disk. A separate check job spent ~22 of
  its 24 min downloading and loading the ~20 GB engine image.
- Triggers: push to `main` and `workflow_dispatch`. The workflow runs only in
  this repository. Until 2026-11-20, Actions were disabled here, and the
  workflow ran from `confidential-dot-ai/confidential-sglang-ci`, which is
  archived after the first release made here. That repo made the first record,
  `images-d0169679925d`. Run 44785601702 here rebuilt the same commit without
  publishing: engine `sha256:8fa664ce…4f1d` and router `sha256:609ab202…f3f6`,
  both builds equal to that record.
- Actions settings: only GitHub's actions, `confidential-dot-ai/*`, and the
  three Docker actions this workflow uses (each allowed at one commit hash);
  hash pinning required; a read-only default token; approval required for
  outside contributors. The upstream workflows that remain on other branches
  (for example `upstream-nightly`) use actions by tag, so they fail at
  startup and run no step.

## Cold-path warmup (2026-11-20)

- `python/sglang/srt/entrypoints/warmup.py`: a custom warmup,
  `confidential_cold_path`, for `--warmups`. It runs upstream's
  `prefill_shapes` (prefill lengths up to 32K), then every sampling path
  (greedy, defaults, top-k, top-p/min-p, penalties, stop strings, JSON
  schema; with and without logprobs), alone and mixed in one batch, then
  decode batch sizes 1 to 64. Custom warmups run in the server lifespan,
  before it listens, so the probes and the router see the worker only
  afterwards.
- Why: staging `staging-39086210fdc6` (Qwen3.5-0.8B, B200) logged 20
  `jit_compile` events after the worker was ready (Triton, SGLang JIT,
  inductor). Each burst stalled the worker; the router's `/health_generate`
  check failed, and clients got 503.
- `confidential/engine/check-image.sh` checks that the warmup is registered.

## Stress suite: the model's reasoning switch (2026-11-21)

- `recipes/deepseek-v41/loadtest/endpoint.py`: `--thinking-kwarg` (the
  `chat_template_kwargs` key, default `thinking`) and `--thinking-default`
  (`on`, `off`, or empty for the model's default). `func_tests.py` and
  `needles.py` apply them to every chat request; `cluster_stress.py` passes
  them to every phase.
- Why: Qwen3.5 thinks by default under `enable_thinking`. On
  `staging-d0d1b05e01e8` 50 of 72 func cases and every needle got empty
  content: the reasoning used the token budget, and `{"thinking": true}` did
  nothing. A Qwen profile passes `--thinking-kwarg enable_thinking
  --thinking-default off`.

## zstd layers: the containerd image store on the build runner (2026-11-21)

- #18 compresses image layers with zstd and loads build #1 with
  `docker load -i` for its check. The runner's classic Docker store cannot
  load an OCI archive with zstd layers (run 44874491789: `open
  .../blobs/json: no such file or directory`), and skopeo refuses zstd for
  `docker-daemon:`.
- `confidential/ci/free-disk.sh` turns on Docker's containerd image store
  (`features.containerd-snapshotter`), which loads it, and bind-mounts
  containerd's root on /mnt, where the image store now lives.

## Images per input commit, not per main commit (2026-11-21)

- `confidential/ci/image-inputs.txt` lists every path that can change the
  bytes of either image: both Dockerfiles and their `.dockerignore`, every
  `COPY` and bind-mount source, and `images.yml` itself.
  `confidential/tests/ci/test_image_inputs.py` fails if a Dockerfile reads a
  path the list does not cover.
- The `source` job computes the input commit
  (`confidential/ci/image_inputs.py`: the newest first-parent commit that
  changed an input). The images are built from it, labelled, tagged
  `sha-<input commit>` and recorded as `images-<12 hex of the input commit>`;
  `SOURCE_DATE_EPOCH` is its commit time. The record format is unchanged.
  The CI scripts (`free-disk.sh`, `check-image.sh`, `oci_listing.py`,
  `release_record.py`) and the tests come from the pushed commit.
- If that release exists (and its record checks for the input commit), the
  run builds and publishes nothing; the summary names the record. A
  `workflow_dispatch` with `publish=false` always builds both images twice,
  and never publishes.
- Why: on 2026-11-21, five full engine builds (~60 min each) ran for four
  small fixes, two of which changed only CI scripts.

## The CUDA graph input copy compiles once per dtype layout (2026-11-21)

- `python/sglang/kernels/ops/memory/small_copy.py`: `_small_copy_kernel` no
  longer specializes on the alignment of its source and destination
  pointers. With the kernel names in `jit_compile` (#22),
  `staging-6569fd307829` showed that almost every compile after ready was
  this kernel: CUDA graph input slices start at batch-dependent offsets, and
  each alignment pattern was another variant. The copies are at most 8,192
  elements, so the generic code costs nothing measurable.
- `recipes/deepseek-v41/loadtest/soak.py`: `--max-bad` allows answers judged
  bad (no tool call, malformed) apart from failed requests (`--max-failures`).
  A small model can miss a tool call at temperature 1.0.

## Stress suite: the load phase takes the reasoning switch (2026-11-22)

- `recipes/deepseek-v41/loadtest/oracle_replay.py` takes its endpoint options
  from `endpoint.add_endpoint_args` (model default still `dsv41`) and applies
  `endpoint.with_thinking` to every request. `oracle_scorecard.py` builds on
  that parser, now a function of its own (`parser()`).
- Why: since `--thinking-kwarg`/`--thinking-default` (2026-11-21),
  `cluster_stress.py` passes both to every phase, but the scorecard declared
  its own endpoint options and exited 2 on them. Every run with the load
  phase failed there (seen on a 4x B200 run of the `dsv41-full` profile).
- `test_cluster_stress.py` parses the load phase's command line with the
  scorecard's parser.

## Stress suite: declared parameters, capacity sheds, metrics and the suite commit (2026-11-23)

- `func_tests.py`: `t_logprobs_rejected` is replaced by `t_logprobs`,
  `t_logprobs_stream` and `t_min_p`, which check the behavior declared with
  the new `--unsupported-params`: a listed parameter must get a clean client
  error (4xx other than 408/429 with an error body, or a 200 stream holding
  only a 4xx error event; never a 5xx, a dropped connection or a timeout) and
  the server must answer the next request; an unlisted one must work.
  `cluster_stress.py` passes `--unsupported-params` to func too. Why: staging
  listed `t_logprobs_rejected` as a known failure because Qwen serves
  logprobs, so the case could not catch a 5xx under DSpark either.
- `overload.py`: `--shed-codes` names the 429 error codes of a capacity shed;
  `--require-shed` then counts only those. Each step records `codes_429`.
  Why: a 429 of a per-address cap or of the key's limit is not a capacity shed.
- `cluster_stress.py`: with `--prom-url` (or direct `--metrics-*` URLs) each
  phase result holds the server's metrics window over that phase
  (`live_metrics.window`), read after the run at the phase boundaries
  (`prom_metrics.PromScraper.snapshot_at`); `--require-metrics` fails the run
  if a window could not be read. `report.json` records `suite.commit`.
- `prom_metrics.py` names each series exactly and joins them with `or`, each
  tagged with `label_replace`. Why: Azure Monitor managed Prometheus refuses a
  regex on `__name__`, so the scorecard's `--prom-url` never worked against
  it, and `or` drops series whose labels are equal apart from the name.
- The `qwen-short` profile drops its known failure; `dsv41-full` declares
  `logprobs,min_p` unsupported.

## Cold-path warmup under DSpark; dsv41-262k runs it on both workers (2026-11-23)

- `python/sglang/srt/entrypoints/warmup.py`: `cold_path_plan()` gives the
  cold-path sampling paths and whether to ask for logprobs, minus what the
  scheduler refuses under the server's speculative algorithm. DSpark refuses
  `min_p` (scheduler.py, any speculative algorithm) and `return_logprob`
  (`validate_dflash_request`); a refused warmup request aborts, the warmup
  raises, and the server never listens. Plain DFlash also drops grammars, UNO
  also drops penalties. A path that loses a parameter still runs the others
  (`top_p` without `min_p`). Without speculation nothing changes.
- `recipes/deepseek-v41/launcher/launch.py`: `--warmups NAMES` passes SGLang
  custom warmups to every worker. `dsv41-262k.env` sets
  `--warmups confidential_cold_path`, so the baked `dsv41-262k.json` plan has
  it on prefill and decode, and `sglang-pair` (which waits for each worker's
  `/health`) reports the pair ready only once both are warm.
- Tests: `test/registered/unit/entrypoints/test_cold_path_warmup.py`,
  `test_launch.py::test_warmups_are_off_by_default_and_reach_both_roles`.

## Engram holder without mlock (2026-11-23)

- `recipes/deepseek-v41/launcher/hold_engram_cache.py`: `--lock auto`
  (default) tries `mlock` and, when it is refused (`EPERM`/`ENOMEM`/`EAGAIN`:
  no `RLIMIT_MEMLOCK` headroom, no `CAP_IPC_LOCK`), releases any partial locks
  and holds the shards unlocked: read-only mappings faulted in with
  `MADV_POPULATE_READ`, populated again every `--refresh-seconds` (300) if
  the kernel reclaimed pages. It logs `mode=locked` or `mode=populated` and
  the resident bytes (`mincore`). `--lock required` keeps the old behavior;
  `--lock off` never locks. `--reserve-gib` (default 32) is the RAM headroom
  check that was hard-coded.
- Why: under C8s the worker's containerd sets no `LimitMEMLOCK`, and the
  chart runs the holder as uid 1001 with no capabilities, so the ~198 GiB
  `mlock` fails and the pair never starts.
- `recipes/deepseek-v41/container/entrypoint.sh` passes `--lock required`:
  the docker recipe's launcher credits only locked pages.
- Tests: `recipes/deepseek-v41/launcher/test_hold_engram_cache.py`.

## The PD decode warmup skips grammars; warmups run once per server (2026-11-23)

- `python/sglang/srt/entrypoints/warmup.py` `cold_path_plan(spec, mode)`: on a
  PD decode server the cold path leaves out the grammar paths (`json_schema`,
  `regex`, `ebnf`, `structural_tag`). A decode warmup request takes the fake
  bootstrap, so no prefill samples its first token under the grammar; the
  grammar refused it ("Grammar accept_token failed ... Tokens not accepted",
  HTTP 500), the warmup raised and decode exited (4x B200, `dsv41-262k`, run
  R1, 10:21 UTC). Prefill still warms the grammar paths.
- `execute_warmups`: with `--tokenizer-worker-num N` every tokenizer process
  runs the lifespan, so each ran the whole warmup (N=4 on `dsv41-262k`). The
  processes of one server (main process ID and start time) now elect one
  with `flock` on a file in `/dev/shm`; it runs the warmups and writes a done
  marker, and the others wait on the lock (none answers `/health` before the
  warmup ends), then skip. `http_server.py` is unchanged, so
  `harden_http.py`'s pinned hash still matches.
- Tests: `test_cold_path_warmup.py` (decode plan; four forked processes warm
  up once and none finishes before the warmup ends).

## sglang-pair: parallel start (2026-11-23)

- `confidential/helpers/pair_supervisor.py`: optional config key
  `parallelStart` (boolean, default `false`). When true, prefill and decode
  start together once the model gate is ready (prefill is spawned first);
  the pair is `starting` until every rank is ready and fails on any worker
  failure or the startup timeout, as before. The chart's pair template sets
  it for `dsv41-262k`. Measured times and peak host RAM: see the PR.
- Tests: `test_pair_supervisor.py` (the key is an optional boolean; decode
  runs while prefill still loads, and the pair is ready only once both are).

## sglang-pair: slow HTTP answers do not stop a warm pair (2026-12-24)

- `confidential/helpers/pair_supervisor.py`: a warm worker that answers
  `/v1/models` late makes the pair `unresponsive`: `/readyz` is 503 and
  `/livez` stays 200 until it answers again. The pair stops for it only once a
  worker has not answered for `progressTimeoutSeconds`; ranks that stall and
  children that exit stop it as before. Before, three late answers in a row
  stopped a pair, and one did after `startupTimeoutSeconds` of uptime.
- `status_request_failed` records the start of a slow spell, and its end if it
  stops the pair, with the time since the last answer in `age_ms`.
- Tests: `test_pair_supervisor.py` (a slow spell past the startup limit keeps
  the pair, silence for the progress timeout stops it, and a worker that was
  never ready still times out).

## A stream refused before any output gets its HTTP status (2026-11-23)

- `python/sglang/srt/entrypoints/openai/serving_base.py`
  `error_response_for_first_chunk`, used by the chat and completions
  streaming handlers: when the stream's first chunk is an error event (an
  admission abort, such as DSpark refusing `min_p` or `logprobs`), the
  request is answered with that error's status, as the non-streaming request
  is, instead of HTTP 200 and `data: {"error": ...}`.
- Measured through the PD router on DeepSeek-V4.1 `dsv41-262k` (4x B200):
  before, chat `min_p` / chat `logprobs` / completions `logprobs` with
  `stream: true` returned 200 with an SSE error; after, 400. Non-streaming
  was already 400. A burst of 64 refused and 32 normal requests: 64x 400,
  32/32 normal 200, both workers healthy, all queues back to 0.
- `test_stream_first_chunk_refusal.py`; `test_serving_chat_stream_errors.py`
  `test_explicit_abort_keeps_status_and_closes_source` now expects the HTTP
  error (that file fails to set up on this fork today, independently).

## DeepSeek-V4.1 weight load: expert-map cache, 2 loader threads (2026-11-23)

- `python/sglang/srt/eplb/expert_location.py` `logical_to_all_physical`: each
  layer's physical-ids-per-logical-expert table is built once (one
  `.tolist()` per layer) and kept with the map tensor's `_version`; an
  in-place change of the map (`update()`, EPLB) rebuilds it. It was a
  `(map == id).nonzero().tolist()` per expert tensor, called from the
  loader's 32 threads under the GIL: 62% of the weight-load samples (py-spy,
  prefill TP0, 4x B200 CC). Same result for every (layer, expert)
  (`test_expert_location_weight_loading.py`).
- `recipes/deepseek-v41/launcher/launch.py --loader-threads N` passes
  `--model-loader-extra-config {"num_threads": N}`; `dsv41-262k.env` sets 2.
  mmap shard reads in a TDX guest collapse with threads per process: 4
  processes x 8 threads read ~5 GB/s each, 4 x 2 threads ~22 GB/s.
- Measured (pair, parallel start, warm kernel cache, page cache dropped):
  target weight load 310 s -> 252 s (2 threads) -> 175 s (both); pair
  `/readyz` 10 min 47 s -> 9 min 32 s -> 8 min 20 s. Functional suite on the
  last boot: 167/168 (t_n2 known), needles to 253K all found.

## Engram holder: populated mode sees reclaim through its own mapping (2026-11-23)

- `recipes/deepseek-v41/launcher/hold_engram_cache.py` `Shard.resident()`
  is the Rss of the holder's own mapping (`/proc/self/smaps`), not
  `mincore()`. For a file the caller cannot write, the kernel reports every
  page resident: as uid 1001 on the read-only model, mincore said 100% while
  reclaim had dropped 43% of a shard, so the populated-mode refresh never
  ran. Reclaim unmaps a page from every process, so the holder's own Rss is
  what is still cached.
- Measured (4x B200, uid 1001, memlock 8 MiB, no capabilities, 30 s
  refresh): a 720 GiB anonymous allocation evicted 40 GiB of the 189 GiB
  Engram. Before: it stayed at 148.9 GiB after the pressure ended. After:
  "refreshed, 43225370952 bytes had been reclaimed" and back to 189.2 GiB.
- Also measured: the old holder fails at once under these limits
  (`OSError: [Errno 12] Cannot allocate memory`), and a declared `IPC_LOCK`
  does not help at uid 1001 (bounding set only; CapEff 0, mlock ENOMEM).

## DeepSeek-V4.1-Flash-1017 with MXFP4 Engram tables (2026-11-22)

- `recipes/deepseek-v41/launcher/prepare_checkpoint.py`: spec
  `1017-mxfp4-engram` = `deepseek-ai/DeepSeek-V4.1-Flash-1017` at `1bae0e10`
  plus only the two Engram shards (`model-00047/48-of-00048`) of
  `nvidia/DeepSeek-V4.1-Flash-1017-NVFP4` at `3ae9c0d3fbbe`. Those shards
  differ from DeepSeek's only in `embed.weight` (FP8 `[N,256]` to MXFP4 as
  `U8 [N,128]`). The config's `engram_embed_*` fields follow the Engram
  source, and `check_engram_tables` checks the `embed.weight` dtype before
  the config is written. The existing spec is unchanged.
- The container env files carry the spec commented out. MXFP4 stays opt-in.
- GPU A/B on 4x B200 (1P1D TP2 with `dsv41.env` flags, engine
  `images-6451872f8845`), FP8 Engram vs MXFP4 Engram:
  - Engram locked in host RAM: 203 GB vs 105 GB.
  - func 159/160 both (`t_n2`), needles 64/64 both, 0 errors or retractions.
  - realmix C=32, 600 s: 2.83M TPM/GPU both, prefix hit 94.6% both, TTFT
    p50 0.39 vs 0.38 s, p99 0.87 vs 3.44 s (one run each), ITL p50 5.0 vs
    4.9 ms.
  - GSM8K (sgl-eval 0.1.3, 1319, temperature 0, no thinking, max 4096):
    96.82% and 96.74% (two FP8 runs) vs 96.13%; paired sign test p=0.08 and
    0.13.
- Before making it the default: rerun the load test for the p99, and a
  harder accuracy eval than GSM8K.


## Run-time compiles at 1M context: warmup, reporting and the seed tree (2026-11-23, uncommitted)

- `python/sglang/srt/entrypoints/warmup.py` `confidential_cold_path`: after
  the short paths, a long-context step prefills an 82,120-token prompt and
  nearly the longest prompt the worker admits (`max_req_input_len` less 1024,
  ending in a 5,003-token chunk), each followed by the same prompt plus 64
  tokens (a short extend on a long cached prefix). The odd tails make the
  last 8K chunk an eager step at M values the 32K warmup never gave (200 and
  5,003: an MXFP8 GEMM tactic bucket, Triton integer classes, MHC splits). Boot never ran a prompt past 32K, so the eager
  prefill above the prefill graph cap (65536), 8K chunks on a near-full
  prefix, the paged mega prefill and decode at long lengths ran first in
  service. Skipped when the worker admits no prompt past about 88K. Two sampling
  paths join the cold path: top_k with top_p (and top_k 1 with top_p); under
  DSpark that combination runs `dflash_utils._adjust_top_p_for_top_k`, a
  `torch.compile` function that no other warmup request reached.
- `kernels/ops/attention/dsv4/attn_metadata_kernels.py` `_small_page_table`:
  `NUM_PAGES` is a runtime argument, not a constexpr. An eager decode or
  verify step passes the batch's live page count, so each length would have
  compiled another variant (up to 4096 at 1M).
- `kernels/jit/utils/compile/loader.py`: a JIT module that ninja builds
  sends `jit_compile` (kernel `sgl_jit_<family>`, the first module arg only)
  to the pair supervisor, like a Triton compile; after serving started it
  also logs a warning. Before, a pair reported only Triton compiles.
- `recipes/deepseek-v41/launcher/launch.py`: workers also get
  `SGLANG_JIT_CACHE_DIR`, `TORCH_EXTENSIONS_DIR` and `CUTE_DSL_CACHE_DIR`
  below the kernel cache dir. Their defaults are under HOME, outside the tree
  that a kernel-cache seed copies.
- `dsv41-b200-1m.env` passes `--warmups confidential_cold_path` like
  `dsv41-262k.env`.
- `srt/mem_cache/memory_pool_host.py` `DeepSeekV4PagedHostPool`: a pool
  with token-granular transfers builds the `transfer_cache_dsv4_mla` JIT
  module at construction (`hisparse.prepare_transfer_cache_dsv4_mla`). Its
  first call was the first HiCache backup or load of a partial page, after
  ready, and no warmup step is sure to evict.
- Tests: `test_cold_path_warmup.py` (long prompt plan and follow-up),
  `test_jit_build_event.py`, `test_dsv4_small_page_table.py` (compile key;
  values under `TRITON_INTERPRET=1`), `test_build_layouts.py` (every compiler
  cache under the kernel cache dir), `test_dsv4_host_pool_transfer_jit.py`. Not GPU-run.


## Logprobs under DSpark and PD (2026-11-23)

- `python/sglang/srt/speculative/dflash_utils.py`: `validate_dflash_request`
  no longer refuses `return_logprob` (upstream dropped that check in #33459;
  our Trim commit bcfc732851 had put it back). The DSpark verify step already
  returns the target's logprobs for every committed token
  (`compute_spec_logprobs`, chain layout: out token (b, j) from logits row
  b * width + j): `log_softmax(logits / temperature)` after penalties,
  logit_bias and the grammar mask, before top-p/top-k and the watermark, which
  is what the non-speculative sampler returns. A PD decode server takes the
  first token's logprob and top logprobs from prefill's metadata row.
- `python/sglang/srt/managers/scheduler.py`: under PD a request whose
  `top_logprobs` exceeds the metadata row width (128) gets a 400 at admission;
  before, prefill's `set_buf` raised and took the prefill scheduler down
  (upstream #49686 adds the same check behind a server argument).
- `python/sglang/srt/entrypoints/openai/serving_completions.py`: under PD,
  completions `echo` with `logprobs` (prompt logprobs) gets a 400. The decode
  server answers and never has the prompt logprobs prefill computed; the
  router merges them only into `/generate` meta_info.
- `python/sglang/srt/entrypoints/warmup.py`: the cold-path warmup runs its
  logprob paths (top_logprobs 2) under DSpark and DFlash too; only UNO skips
  them.
- `recipes/deepseek-v41/loadtest/func_tests.py`: a served `t_logprobs` /
  `t_logprobs_stream` checks that logprobs are well formed (one per completion
  token, finite, <= 0, k descending alternatives, under greedy the chosen token
  is the best one). `dsv41-full` declares only `min_p` unsupported; add
  `logprobs` to `--unsupported-params` for a gateway that still refuses them.
- Tests: `test/registered/unit/spec/test_dspark_spec_logprobs.py` (greedy
  accept + chain logprobs, non-spec semantics before top-p, per-token
  assembly, PD first token + stop inside an accepted run),
  `test_serving_completions.py::test_pd_refuses_echo_with_logprobs`,
  `test_cold_path_warmup.py`, `test_cluster_stress.py`. Not GPU-run.

## SSE keep-alives while a stream waits for its first token (2026-11-25)

- `python/sglang/srt/entrypoints/openai/serving_base.py` `prefetch_first_chunk`
  and `KeepaliveStreamingResponse`, used by the chat and completions streaming
  handlers. The handlers held the HTTP response until the first output token,
  so a long prompt left the connection silent for the whole prefill: on 4x
  B200 DeepSeek-V4.1 (`dsv41-1m`, idle server) 871K tokens gave 36.6 s and
  885K tokens 51.1 s with no byte sent, not even the headers. OpenRouter asks
  providers to send SSE comments as keep-alives or it may time the request out
  and fall back to another provider.
- Now the handler waits for the first chunk at most
  `SGLANG_STREAM_KEEPALIVE_AFTER_S` (5 s). If it is not there, the response
  starts with HTTP 200 and sends `: keep-alive` every
  `SGLANG_STREAM_KEEPALIVE_INTERVAL_S` (10 s) until output starts. Errors that
  show up within the 5 s (tokenization, context length, admission refusals)
  keep their HTTP status; a later one goes in-stream as `data: {"error": ...}`
  then `data: [DONE]`, as mid-stream errors already do.
  `SGLANG_STREAM_KEEPALIVE_AFTER_S=0` restores the old behavior.
- Chat applies it only on the OpenAI wire (DeepSeek's recipe uses it); the
  Kimi K3 wire builds its headers from the first engine event and keeps
  waiting.
- The response owns the pending first-chunk task: a client that leaves before
  output, or a failed send, cancels it and closes the engine stream.
- Tests: `test_stream_first_chunk_refusal.py` `TestStreamKeepalive` (fast
  stream unchanged, keep-alives then output, late validation error in-stream,
  headers before the first chunk over ASGI, disconnect and send failure
  cancel the request).
- 2026-12-05: the `SGLANG_STREAM_KEEPALIVE_AFTER_S` clock starts only after
  tokenization and validation. The tokenizer manager sets the request's
  `validated_event` (`_mark_validated`: single requests, batch tokenization,
  sequential batches, parallel sampling) before it sends the request to the
  scheduler, and `prefetch_first_chunk` waits for it first. A prompt over the
  context length now gets HTTP 400 however long its tokenization takes,
  instead of a 200 and an in-stream error. That first wait also covers a
  remote media fetch and the pause gate of a weight update, so it is bounded
  by `SGLANG_STREAM_VALIDATE_WAIT_S` (120 s; 0 = no limit), after which the
  stream answers 200 and keep-alives as before. Tests:
  `TestStreamValidatedBeforeOk`.

## Penalties reach the DSpark verify logits (2026-11-25)

- `python/sglang/srt/speculative/dflash_utils.py`
  `apply_dflash_verify_logits_adjustments`, `dspark_verify.py`
  `verify_logits_adjustments_are_noop` and `dflash_worker_v2.py` read
  `sampling_info.acc_linear_penalties`, a field that no longer exists. Under
  overlap scheduling `SamplingBatchInfo.copy_for_forward` folds the
  penalizers into `acc_additive_penalties` (frequency, presence) and
  `acc_scaling_penalties` (repetition) and drops the orchestrator, so verify
  saw no penalties at all: they shaped only the prefill-sampled first token,
  and greedy steps took the graph accept that skips adjustments.
- Verify now adds the additive penalties and then applies the scaling ones to
  every verify row, in the sampler's order. Penalized steps leave the
  adjustment-free fast paths (graph accept, simulated greedy); the
  vocab-sharded accept already declined them. With a grammar mask as well,
  the scaling goes on the logits before the folded additive/mask/bias buffer
  (the sampler scales after adding; only a request with both a repetition
  and a frequency/presence penalty and a grammar sees the difference).
- Tests: `test_dspark_min_p.py` `TestPenaltiesReachVerify` (fail on the old
  code).

## A long prefill no longer blocks short requests under HRRN (2026-11-25)

- `python/sglang/srt/managers/schedule_policy.py`
  `shortest_prefill_chunk_limit` now also runs under `hrrn`, the prefill
  policy every DeepSeek-V4.1 env uses. While a long prompt is mid-prefill,
  its next chunk leaves room in the chunk budget for the shorter requests at
  the head of the waiting queue (priority order), so they prefill in the same
  step instead of waiting for the whole long prompt (37 to 51 s for 870K to
  885K tokens on 4x B200). The chunk keeps at least
  `SGLANG_HRRN_CHUNK_MIN_SHARE` (0.25) of the budget, so a long prompt still
  progresses under a steady stream of short ones; 1 turns the reservation off.
  `shortest-prefill-first` is unchanged.
- Tests: `test_schedule_policy.py`
  `test_hrrn_reserves_for_short_requests_and_keeps_a_floor`.
- 2026-11-25, second half: the penalizers themselves never saw DSpark's
  tokens. `prepare_for_decode` returns early for speculative decoding before
  `cumulate_penalty_output_tokens`, and EAGLE feeds them in its own prep but
  DFlash/DSpark (`dflash_info_v2.py` `prepare_for_decode`) did not, so the
  counts stayed at zero (and `min_tokens` would never have released EOS once
  verify applied it). Each request now tracks `penalty_fed_output_len`
  (reset when an orchestrator starts its penalty state) and DSpark's decode
  prep feeds every committed token not yet seen, as one padded block
  (`cumulate_output_token_block` on the four penalizers). Measured on 4x B200
  before: greedy "banana" x299 with presence 2, frequency 2 or repetition 1.5,
  identical to no penalty. Tests: `test_penaltylib.py`
  `TestSpeculativeTokenBlock`.

## A lost rank takes its server down, nonzero and without SIGKILL (2026-11-27)

Ported from the CED v2 lanes to plain PD (`ced_pair_stop`, generic despite its
name; the DSV4.1 launcher watches its marker path):

- `kill_process_tree` SIGTERMs children holding a GPU device and waits for them
  (`SGLANG_KILL_TREE_GPU_WAIT_S`, 30 s), never SIGKILLs them (SIGKILL of a CUDA
  process has left the confidential VMs' driver in NV_ERR_NO_MEMORY), and leaves
  an orderly-stop marker for the server first.
- A scheduler leaves its server's stop marker when its loop raises (then exits
  1, not 0) or when it is SIGTERMed outside the server's orderly stop (then
  drains its GPU work for at most 1 s and exits 143; it never aborts a
  communicator). The server's subprocess watchdog leaves it for a child that
  died, and SIGTERMs a uvicorn multi-worker supervisor, which drops SIGQUIT.
- Each tokenizer polls the marker (its own pid, or its parent's under uvicorn)
  every 0.5 s: /health answers 503, the stop skips the drain, keeps answering
  503 for at least 3 s (a uvicorn worker until its supervisor's SIGTERM, up to
  30 s, so it is not restarted), and exits 3; the server process exits 3 at exit
  whenever its marker is there, also after an orderly stop. A deliberate stop
  (`docker stop`) still exits 0: once the orderly-stop marker is there (the
  launcher's teardown, or `kill_process_tree` stopping any child), no failure
  marker is written and the subprocess watchdog stops without the crash path.
- Tests: `test_kill_process_tree_gpu.py`, `test_server_stop_marker.py`,
  `test_subprocess_watchdog.py`.

## A room that fails in PD bootstrap fails on decode at once (2026-11-27)

- Seen on lane 12 (about 1 in 2,100 requests): decode sent a room's KV
  indices, prefill timed the room out 300 s later in `KVPoll.Bootstrapping`
  ("fail to receive the KV indices"), and decode held the request until the
  client gave up 10 min later (the recipes set decode's
  `SGLANG_DISAGGREGATION_WAITING_TIMEOUT` to 1200 s; prefill's bootstrap
  timeout stays 300 s).
- `common/conn.py` `update_status` now runs under a status lock, and both
  `clear()`s pop the room under it (ported from upstream #52976 and the
  non-PP part of #53037). Unlocked, indices that arrived while the prefill
  sender was opening the room could have their WaitingForInput overwritten
  by the sender's Bootstrapping, leaving a room with its indices received to
  wait out the bootstrap timeout. The lane 12 case fits this (indices sent in
  the same second prefill opened the room), but the logs cannot confirm it.
- A prefill bootstrap timeout now goes through `conclude_failure`, which sends
  the Failed status to decode. Prefill does not know a room's decode until its
  indices arrive, so mooncake's `bootstrap_failure_targets` adds every live
  registered decode rank; a decode that does not hold the room drops the
  status. Other backends keep the local-only failure. Upstream main
  (2026-11-27) still fails the room on prefill only.
- `common/index_log.py`: each manager keeps the last index-exchange lines of
  4096 rooms (prefill: request opened, indices received from which decode rank;
  decode: indices sent to which prefill rank). They are logged with the
  prefill bootstrap timeout, with decode's waiting timeout and with every Failed
  status decode gets from prefill. `SGLANG_LOG_DISAGG_KV_INDICES=1` also logs
  every line at INFO.
- Tests: `test_pd_bootstrap_failure.py` (real zmq status socket as the fake
  decode; opening race replayed deterministically).

## dsv41-1m-ced: CED-split 1M profile for one 4x B200 pair (2026-11-25)

- `recipes/deepseek-v41/container/dsv41-1m-ced.env` (baked as the launch plan
  `dsv41-1m-ced`): prefill runs only the encoder layers 0-20 as a two-stage
  pipeline (0-7 | 8-20, no DSpark) on GPUs 0-1; TP2 DSpark decode on GPUs 2-3
  replays each prompt's tail (layers 20-39). Prefill pool sized by the
  launcher (24 GiB transient reserve): 41,025,536 tokens, no HiCache. Decode
  pool 4,194,304.
- Boot on 4x B200 (overlay image on dsv41-1m cdac82bd1e), GiB per GPU:
  stage 0-7 weights 59.9, pool 7.8, graphs 3.2, free 102.5 at ready; stage
  8-20 weights 93.0, pool 28.5, graphs 5.4, free 46.4; decode 144.3 + 4.0
  draft, pool 11.4, graphs 5.3, free 7.7. Boot 1,842 s.
- Qualification: needles 10/10 to 1,043,688 tokens, func 168/168, 0 TP
  divergence, 0 NVRM. Realmix C=32: 2.36M TPM/GPU, hit .946, TTFT p50/p99
  0.63/1.77 s, ITL p50 5.1 ms (TP2 dsv41-1m: 2.66M, 0.48/0.90 s). C=64: 3.34M,
  hit .924, TTFT 0.91/3.83 s, no retractions. Overload 429 only. A lone 870K
  prompt: first token 14.8 s (TP2: 35 s); short requests during it p50 0.83 s.
- Open: decode pre-captured the CED late graphs for 128 and 256 tail rows only
  (the rest hit SGLANG_DSV41_CED_GRAPH_MIN_FREE_GB and run eagerly), and 471
  requests arrived without CED boundary state so decode re-ran the encoder
  (perf only). Both cost throughput at C=32.

## sglang-pair: several prefill workers (2026-12-04)

- `confidential/helpers/pair_supervisor.py`: a pair config may list one
  decode worker and one or more prefill workers (2 to 8 workers), as in the
  plan `dsv41-b300-4x-ced` (two TP1 CED prefills and one TP2 decode on a
  4x B300). GPUs are assigned in config order, prefills first. Each worker
  gets `SGLANG_PAIR_RANK_BASE`, the ranks of its role's earlier workers, so
  progress records, diagnostics and events of two prefills never share a
  rank. `worker_ready` carries `rank` (the worker's first rank) when its role
  has several workers; a role's late `jit_compile` events are reported once
  all of its workers are ready. A role with one worker behaves as before.
- `python/sglang/srt/utils/pair_progress.py` `initialize`: adds
  `SGLANG_PAIR_RANK_BASE` (default 0) to the scheduler's rank. It is read
  like `SGLANG_PAIR_ROLE` and `SGLANG_PAIR_RUN_DIR` (set by the supervisor,
  not a server option).
- Tests: `test_pair_supervisor.py` (one decode and any number of prefills;
  distinct names and rank bases; two prefills start, report readiness with
  their ranks, write their own progress files, and a stall of the second
  fails the pair), `test_pair_progress.py` (a second prefill's progress file
  follows the first's ranks; fails without the change).

## Router TLS prefers X25519MLKEM768 (2026-12-03)

- rustls uses the aws-lc-rs provider with `prefer-post-quantum` instead of
  ring, which has no ML-KEM: the `--service-discovery` Kubernetes client, the
  TLS listener and the worker TLS client offer X25519MLKEM768 first. Details:
  `confidential/router/CHANGES.md`.
- In the pinned recipes only the `--service-discovery` Kubernetes API link
  uses TLS: discovery registers workers as `http://<pod IP>:<port>`. ring
  stays linked through other crates but is no longer the installed provider.

## Router: service discovery without a kubeconfig (2026-12-07)

- `sgl-model-gateway/src/service_discovery.rs`: the discovery client is built
  from four `CI_ROUTER_KUBE_*` environment values, not from a kubeconfig,
  which can name a command that the Kubernetes client runs. A router started
  with `--service-discovery` needs all four, so confidential-inference must
  set them in its chart before it pins a record with this router. Details and
  tests: `confidential/router/README.md`, "Kubernetes client".

## Pillow 13.0.0 in the engine image (2026-12-07)

- `confidential/engine/requirements.in`: pillow 12.3.0 to 13.0.0
  ([vulnwatch#892](https://github.com/confidential-dot-ai/vulnwatch/issues/892)).
  `confidential/ci/test-requirements.in` follows.
- `python/sglang/srt/multimodal/deepseek_v41_image_processing.py`
  `patchify_image`: the PIL path resizes in two bicubic passes in Pillow
  12.3's order (`resize_bicubic`), so its patches match Pillow 12.3 and the
  Rust and GPU backends. Pillow 13 resizes height first when the height
  shrinks more than twice as much as the width.
- `python/pyproject*.toml` keep `pillow<13`: sglang-mm, the DSV4.1 GPU path,
  the Triton Lanczos kernel and dynamo-multimodal reproduce Pillow 12.x.
- Tests: `test_deepseek_v41_image_processing.py` (fails under Pillow 13
  without the change).
- The bump is safe because every engine image path resizes in Pillow 12.3's
  order in code: DSV4.1's PIL path through `resize_bicubic`, the Rust
  (`resize_passes`) and GPU (`materialize_image_gpu`) paths width first. A
  new processor that calls PIL's resize directly must be checked against
  Pillow 13 first.

## dsv41-b300-4x-ced-1214: 4x B300 plan for DeepSeek-V4.1-Flash-1214 (2026-12-18)

- `recipes/deepseek-v41/container/dsv41-b300-4x-ced-1214.env` (new):
  `dsv41-b300-4x-ced.env` with the official 1214 checkpoint and two env
  values on every worker. `SGLANG_DSV41_NON_BOS_EXPERT_GUARD=1` turns on the
  1214 non-BOS expert guard. `auto` alone would depend on the names (it looks
  for `1214` in the basename of the model path or served name, and the
  chart's model path `/mnt/c8s-data/models/<volume>` need not have it); the
  explicit `1` makes the plan independent of both. The guard's expert ids are
  1214's, so the 1017 plan must not set it, and this plan must only run on
  the 1214 checkpoint.
  `SGLANG_TOOL_STRICT_LEVEL=1` gives requests with tools and `tool_choice`
  auto the DSV4.1 tool-call structural tag (xgrammar; required and named
  choices had it already), so a call can only name a declared tool
  and its arguments must match the tool's schema, unless the tool sets
  `strict: false` (xgrammar 0.2.7 treats a missing `strict` as strict; level 2
  would hold `strict: false` tools to their schema too).
- Baked as `/opt/sglang/layouts/dsv41-b300-4x-ced-1214.json`; the 1017 plan
  `dsv41-b300-4x-ced` is unchanged.
- Tests: `test_build_layouts.py` (the 1214 plan equals its base plus exactly
  those two values on all three workers; the base carries neither) and
  `test_deepseekv41_detector.py` `TestDeepSeekV41ToolStrictLevel` (with
  `tool_choice` auto: no grammar at level 0; at level 1 a valid call and plain
  text pass, and a missing, extra or mistyped argument and an undeclared tool
  fail; a `strict: false` tool takes an extra argument at level 1, not at
  level 2).
- Strict tool calls checked on CPU with xgrammar 0.2.7 and the DSV4.1
  tokenizer: valid calls and plain text are accepted; an unknown tool, an
  unknown or missing required parameter, a non-integer integer, an enum value
  outside the set and an empty calls block are rejected. Not GPU-run.

## Engine apt: our copy of the snapshot first (2026-12-19)

- `confidential/engine/Dockerfile`: apt reads the pinned snapshot through a
  mirror list: our copy of it first (filled by confidential-os-builder's
  `bin/mirror-apt-snapshot`, the same signed `InRelease`, indices and `.deb`s),
  `snapshot.ubuntu.com` at the same timestamp second, file by file. A
  `snapshot.ubuntu.com` outage no longer fails the engine build once our copy
  holds the engine's packages. apt checks the Ubuntu signature and every hash
  as before, so the installed files are the same; only the `RUN` line in the
  image history changes.

## dsv41-b300-4x-ced-1214-dfsm: the 1214 plan on the device_fsm grammar backend (2026-12-19)

- `recipes/deepseek-v41/launcher/launch.py`: `--grammar-backend {xgrammar,device_fsm}`
  sets every worker's `--grammar-backend`; unset, the workers keep SGLang's
  default (xgrammar) and their commands do not change.
- `recipes/deepseek-v41/container/dsv41-b300-4x-ced-1214-dfsm.env` (new):
  `dsv41-b300-4x-ced-1214.env` with `DSV41_EXTRA_ARGS=--grammar-backend device_fsm`,
  baked as `/opt/sglang/layouts/dsv41-b300-4x-ced-1214-dfsm.json`. The 1214 plan
  is unchanged, so a deployment picks either.
- Tests: `test_launch.py` (the flag reaches all three workers, and only when
  set), `test_build_layouts.py` (the -dfsm plan is the 1214 plan plus that
  flag on every worker, same env). device_fsm is CPU-tested only; not GPU-run.

## CP2 checkpoints: 2-bit CP Engram tables in place of the fp8 ones (2026-12-21)

- A CP2 checkpoint is a DeepSeek-V4.1 checkpoint whose Engram lookup tables
  (`layers.{L}.engram.embed.{weight,scale}`) are replaced by 2-bit CP trellis
  tables: `config.json` declares `quantization_config.engram_embed_quant: "cp2"`,
  and `cp2_index.json`, `cp2_tlut.safetensors` and the CP2 row shards sit beside
  the weights. Every other tensor, including the Engram layers' `q_weight`,
  `k_weight` and `wkv.*`, is the base checkpoint's, byte for byte. The weight
  index lists neither the fp8 tables nor the CP2 shards.
- `recipes/deepseek-v41/launcher/pack_engram_cp2.py` (new) builds one from a base
  checkpoint and a CP2 table directory: base files hard-linked, the Engram shards
  rewritten without the two tables (bytes copied, not decoded), index and config
  derived, the CP2 files added. Refused before anything is written: tables whose
  layers or shapes differ from the checkpoint's, a missing or truncated CP2 file, a
  shard name that is a path or a base file's, and an `--out` in `--base` or equal to
  `--cp2`. Packing again replaces every file that is not already the source's.
- `python/sglang/srt/layers/engram.py`, `engram_cp2.py`: on a CP2 checkpoint the
  Engram layer owns no fp8 parameters and looks every row up in CP2, from the model
  directory (`SGLANG_DSV41_ENGRAM_CP2_DIR` still overrides). A host
  (`SGLANG_DSV41_ENGRAM_CP2_HOST_SHARD=k/n`) also reads the other hosts' shards,
  its own in place, and maps them only after it serves its own (mapping earlier
  deadlocks the hosts); a reader (`..._READ_SHARDS=n`) maps every host's shard; a
  worker with neither keeps the whole table in its own GPU memory. CPU staging is
  refused. An fp8 checkpoint with a CP2 directory behaves as before (hosts look up
  in fp8, only readers use CP2).
- `launch.py --engram-cp2` (CP2 checkpoints): prefill i gets
  `HOST_SHARD=i/num_prefill`, decode `READ_SHARDS=num_prefill`, CPU staging and
  the host table off; it overrides the layout build's `--cpu-engram-staging` /
  `--resident-engram-pid` and needs TP1 prefills. Preflight fails when the flag and
  the checkpoint's `engram_embed_quant` disagree, counts no Engram host RAM,
  skips the host mapping probe, and checks every CP2 file (`pack_engram_cp2.check_cp2_dir`).
  The `--memory-profile` prefill estimate counts the hosted shard (23.6 GiB with two
  prefills), so `--max-total-tokens auto` gives a smaller pool; the `-1214-cp2` plan pins
  the 1214 plan's 43450368 tokens, which left 32 GiB free per prefill GPU under load. `hold_engram_cache.py` marks ready at once
  (`mode=none`) on a CP2 checkpoint instead of failing on a missing fp8 table.
  The prefills map each other's shards while loading, so such a pair must start its
  workers together: sglang-pair needs `parallelStart: true`, which it defaults to false
  and confidential-inference's chart sets (`inference.pair.parallelStart`). One by
  one, the first prefill waits for the second until the startup timeout (4x B300,
  2026-12-21 and 2026-12-23). With more than one prefill the flag turns on
  `--parallel-load`, which otherwise needs CPU staging.
- `launch.py --engram-cp2-dir DIR` (fp8 checkpoints; DIR relative to `--model`
  unless absolute): every worker gets `SGLANG_DSV41_ENGRAM_CP2_DIR`; prefill i keeps
  its fp8 lookups, staging and holder and also hosts `HOST_SHARD=i/num_prefill`;
  decode gets `READ_SHARDS=num_prefill` with CPU staging, staging prefetch and the
  host table off, and a `--decode-env` override of those is refused. Exclusive with
  `--engram-cp2`; needs TP1 prefills. Preflight wants fp8 tables in the checkpoint
  and `cp2_index.json` in DIR. No prefill reads another's shard, so the default
  one-by-one start works.
- `dsv41-b300-4x-ced-1214-cp2.env` (new): the 1214 plan on the CP2 checkpoint
  (Confidentialai/DeepSeek-V4.1-Flash-1214-Engram-CP2bit) with `--engram-cp2`,
  minus the decode-only staging settings; no HiCache. 4x B300, 128 realmix sessions
  (2026-12-23, same engine): 59.9 ms per decode step, 11.4K output tok/s, TTFT
  p50/p99 0.56/0.84 s, ready in 541 s, vs 53.7 ms, 12.5K, 0.64/1.33 s and 1474 s with
  `--engram-cp2-dir` (fp8 prefills, decode on CP2), which also pins ~203 GB of fp8
  tables in host RAM; single stream on short chat prompts 127-145 tok/s. The extra
  decode time is in the forward (run_batch 18.4 -> 24.0 ms per step); not profiled.
  With a 256 GiB HiCache tier the same plan ran 68 ms per step (2026-12-21).
- Tests: `test_engram_cp2_export.py` (a host maps its tables only once it serves;
  shard addresses; a CP2 checkpoint builds no fp8 tables in any role, refuses CPU
  staging), `test_engram_table_format.py`, `test_launch.py`,
  `test_hold_engram_cache.py`, `test_pack_engram_cp2.py`, `test_build_layouts.py`.
  On GPU, decode reading CP2 with fp8 prefills (2026-12-16, 4x B300: GPQA Diamond
  91.41% vs 91.67%). The plan as baked by the launcher, with the workers started
  together, booted and ran the numbers above (2026-12-23). Again on engine
  images-2f18f91b70fd plus these files (2026-12-24): functional 168/168, needles 64/64,
  128 sessions 11.7K output tok/s, TTFT p50/p99 0.56/1.87 s. Release image not booted.

## 1214 plans: prefill graphs for short prompts, decode polling every step (2026-12-23)

- `dsv41-b300-4x-ced-1214.env`, `-1214-dfsm.env` and `-1214-cp2.env` add
  `--prefill-graph-bs 16,32,64,128,256,512,1024,2048,4096,8192` (the chunk, 12288,
  is still added) and set `--decode-polling-interval 1` (was 2).
- A prefill graph replays only when padding at most doubles the token count
  (`_MAX_PREFILL_CUDA_GRAPH_PADDING_FACTOR`), so with 256 as the smallest bucket
  every prompt under 128 tokens ran eager. 4x B300, idle, one request at a time:
  prefill forward ~240 -> ~70 ms and TTFT 540-570 -> 340-370 ms for 14-110 token
  prompts; 128+ token prompts unchanged (~165-185 ms). Startup 1474 s, no NVRM.
  The other half of the short-prompt cost, decode's eager tail replay for tails
  under the 128-row window (~220 vs ~52 ms), is not addressed here.
- Decode reserves a new request's KV, which prefill waits for before it starts,
  in its polling pass; every step instead of every other one. Realmix 128 sessions
  (cluster-stress, 90 s warmup + 240 s): TTFT p50 0.72 -> 0.64 s, p99 1.47 -> 1.33 s,
  8.35 vs 8.29 steps/s, 12.4K vs 12.5K output tok/s (one run each).
- Measured on the `dsv41-b300-4x-ced-1214-cp2` layout as it was then (fp8
  prefills, decode on CP2); the 1017 plan
  (`dsv41-b300-4x-ced.env`) is unchanged.

## Tool-call grammars leave out string lengths and patterns (2026-12-30)

- Every tool-call grammar takes its tools through `grammar_tools`
  (`function_call/utils.py`): the base `get_structural_tag`, the detectors that build
  their own tag (Ernie 5.5, Kimi K2), the legacy structural tag that other detectors
  fall back to, and the JSON-array constraints (including IQuest's named tool). Two keep
  their bounds on purpose: the response-template detectors (Beam) hold `pattern`
  and lengths in raw-text regexes (`test_beam_response_template.py`), and Kimi K3's
  raw-text arguments rely on a `pattern` to stop a value from running into the next
  call (`test_parallel_tool_calls_false_rejects_second_call`). It drops `pattern`, `minLength` and a
  `maxLength` above `XGRAMMAR_UNROLLED_REPEAT_MAX` (128) from each tool's schema,
  whether or not the tool sets `strict`. A `maxLength` up to 128 stays: xgrammar
  unrolls that repetition into states whose masks it caches (`kUnzipThreshold` in its
  `grammar_functor.cc`). Names, required and extra arguments, types and enums are
  still enforced. The tools in the prompt and in the request are unchanged, and so
  are `response_format` schemas.
- DeepSeek V4.1 writes string arguments as raw text, and xgrammar cannot cache the
  masks of a bounded raw string: past about 130 characters each mask rescans the
  vocabulary, on the scheduler thread, while the whole batch waits. With
  `SGLANG_TOOL_STRICT_LEVEL=1` (the 1214 plans) that applied to every request whose
  tools carry such a keyword.
- CPU, xgrammar 0.2.7, one request, six verify positions per decode step, a string
  argument with `maxLength` 1000: 120 -> 0.04 ms per step. xgrammar 0.2.9 is as slow.
- In a JSON string, xgrammar's length bounds also forbid escapes, so a nested
  argument with `maxLength` could not hold a newline or a quote. That still applies
  to a kept `maxLength` (128 or less); `response_format` schemas keep all bounds.
- Dropping every bound let about 0.6 % of bounded arguments overshoot their
  `maxLength` (bed, prod mode, 50 concurrent); keeping the short ones covers the
  usual identifier and enum-like fields.
- Tests: `test_deepseekv41_detector.py` `test_string_bounds_in_the_grammar` (both
  sides of 128 in the DSV4.1 grammar), `test_tool_grammar_string_bounds.py`
  (`grammar_tools`, the Ernie 5.5 and Kimi K2 tags, the legacy tag at strict levels 1
  and 2, the JSON-array constraint, IQuest's named tool). Not GPU-run.
