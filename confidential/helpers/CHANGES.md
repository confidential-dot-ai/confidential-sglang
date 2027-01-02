# confidential/helpers: what moved here, from where, and why

The chart's worker helpers and the build-time hardening of the engine image
live only in this repository now. They came from
`confidential-dot-ai/confidential-inference` `images/sglang-confidential/` at
public `main` `0d27717` (#334, "Worker: report run-time kernel compiles
(jit_compile)", which merged while this was being done; it includes #315
structured log events and #316 refused logging settings), and from this
repository's own `recipes/deepseek-v41/chart/vendor/`.

## Files

| Here | From | SHA-256 here | Change |
| --- | --- | --- | --- |
| `wait_for_model.py` -> `/usr/local/bin/wait-for-model` | public `0d27717` | `45efebc0…ccc37a6c` | unchanged (has the `jit_compile` watcher) |
| `fetch_model.py` -> `/usr/local/bin/fetch-model` | public `0d27717` | `84d2144c…3f002b23e` | unchanged |
| `dcgm-counters.csv` -> `/etc/dcgm-exporter/counters.csv` | public `0d27717` | `2bf06792…1ccbec7` | `DCGM_FI_DEV_CLOCKS_EVENT_REASONS` and `DCGM_FI_DEV_CC_MODE` commented out: dcgm-exporter 4.10.0 refuses them |
| `harden_http.py` (build time, `--variant pd`) | public `0d27717` (`6796a87c…`) | `19eff6b4…31955ee` | `pd` hashes re-pinned to this fork's files; the unused `ordinary` variant (upstream 71de97b) removed |
| `harden_media.py` (build time) | public `0d27717` (`22e161e7…`) | `ea18f7a0…bfb357d` | ported to upstream's split of `srt/utils/common.py` (#48781); hashes re-pinned |
| `harden_dist.py` (build time) | public `0d27717` (`a119ff2f…`) | `925bc1db…a7bade49b` | hashes re-pinned to this fork's files; the old `release`/`diagnostic-fork` sets removed |
| `pair_supervisor.py` -> `/usr/local/bin/sglang-pair` | `recipes/deepseek-v41/chart/vendor/` (public a59231a `images/sglang/`) | `51769868…40ddb80a5` | unchanged |
| `pair_diagnostics.py` -> `/usr/local/bin/pair_diagnostics.py` | same | `a5e0b806…99f78fa61` | unchanged |
| `private_log_sink.py` -> `/usr/local/bin/private_log_sink.py` | same (public `images/sglang-router/`) | `1a865cfd…f06bd09` | unchanged |
| `../simulator/upstream/` | public `0d27717` `images/sglang-confidential/simulator-upstream` (sgl-project/sglang PR 33824 at `5e6af31`) | same git tree as public | unchanged |
| `../simulator/patches/sglang-simulator-{replay-only,parser-flags-noop,prefix-length}.patch` | public `0d27717` `images/sglang-confidential/patches/` | `7b911611…`, `9c654801…`, `e819be5b…` | unchanged |
| `../simulator/patches/sglang-simulator-fork-imports.patch` | new | `1a419145…7cf51f1` | see "Simulator" |
| `../tests/helpers/` | public `0d27717` `tests/images/sglang-confidential/`, and the pair tests public removed in #310 (`10bb59d^` `tests/images/sglang/test_pair_*.py`, `pair_fake_worker.py`) | | paths changed; sources read from this checkout instead of downloaded |
| `../engine/check-image.sh` | `recipes/deepseek-v41/chart/check-image.sh` | | extended to the one engine image |

Removed, because the one engine image (`confidential/engine/`) replaces them:
`recipes/deepseek-v41/chart/{Dockerfile,Dockerfile.dockerignore,build.sh,check-image.sh,vendor/}`
and `recipes/qwen35-0.8b/container/{Dockerfile,build.sh,vendor/}`. The two
vendor directories held duplicate (older) copies of the helpers above. The
recipe READMEs now point at `ghcr.io/confidential-dot-ai/confidential-sglang/engine`.
`recipes/qwen35-0.8b/container/serve.sh` stays as a `docker run` helper; the
image has no entrypoint, so it is run as
`docker run IMAGE /opt/sglang/recipes/qwen35-0.8b/container/serve.sh serve`.

Not moved: public `test_recipe.py` (it tests the public Dockerfile, which this
repository does not use) and `test_no_model_weights_in_git.py` (it reads the
public repository's deployment fixtures). `smoke.py` (CPU simulator smoke on a
built image, needs Docker), `inference_check.py` and `mooncake_integrity.py`
(GPU tools) moved as they are; pytest does not collect them.

## Review: harden_http.py against this fork

Files: `python/sglang/srt/entrypoints/http_server.py` `fcd651b9…` and
`python/sglang/launch_server.py` `0d47833b…` (the hashes the fork's vendored
copy already pinned after the upstream 314bce7 sync; the files are unchanged
since). The current public policy adds the `launch_server` refusal of startup
settings that log or dump request data (#316, `REFUSED_SERVER_ARGS`). All ten
refused fields exist in this fork (`srt/arg_groups/fields/observability.py`,
`spec.py`) and default to off; `ServerArgs` is still the flat dataclass, so
`getattr(server_args, name)` reads them.

Applied to this fork: 91 route declarations go to 41, the serving set
(health, ready, model/server info, generate/encode/classify, OpenAI
completions/chat/embeddings/tokenize/detokenize/audio/realtime/models/score/
responses/rerank, Ollama, Anthropic messages, SageMaker `/ping`, Vertex).
Upstream 314bce7 no longer has the `get_load` and `sagemaker_chat_completions`
(`/invocations`) handlers. New admin routes such as `/plugin_weight_update` and
`/get_hicache_l3_cache_layout` are removed. `app.include_router(v1_loads_router)`
stays (`/v1/loads`, as in public); the elastic EP router is removed. OpenAPI,
docs and redoc are off. `launch_server.run_server` refuses every frontend
except the Python HTTP one (Rust server, gRPC, encoder-only, Ray,
`DUMPER_SERVER_PORT`).

## Review: harden_media.py against this fork

Upstream #48781 (in 314bce7) split `srt/utils/common.py`: the media loaders
(`_assert_media_url_allowed`, `download_remote_media`, `get_mm_http_session`,
`load_audio`, `_load_image`, `load_image`, `get_image_bytes`,
`_normalize_video_input`, `get_video_bytes`) moved unchanged to
`srt/multimodal/media_io.py`, and the processors import them from there. The
set of files that fetch URLs or open request-named files is otherwise the same
as at a7fd2e1 (checked by grepping both trees for downloads, `file://`,
`urlopen`, sessions and video/audio loaders). Port:

- every `srt/utils/common.py` key is now `srt/multimodal/media_io.py`; the
  injected code imports `inline_media_bytes`/`inline_media_container` from
  `sglang.srt.multimodal.media_io`; the injected block imports `re`, which
  `media_io.py` does not;
- the import-line edits of `mimo_v2.py`, `moss_vl.py`, `inkling.py`,
  `bailing_mm.py` and `mimo_audio.py` (`media_io.` instead of `common.`) match
  the new import lines;
- `inkling.py` now resolves URLs inside `try/except CLIENT_MEDIA_EXCEPTIONS`;
  the edit replaces the data:/http(s) branches inside that `try` with
  `return inline_media_bytes(url)`;
- `inkling/image_processing.py` and `inkling/feature_extraction.py` now wrap
  the file read in `try/except OSError`; the edit replaces the whole
  read-and-handle block with the inline-only `ValueError`.

The policy itself is unchanged: inline bytes, `data:` URL or base64 only;
Pillow opens only JPEG/PNG/WEBP/GIF; FFmpeg gets only known binary containers
without playlist or manifest markers; the Transformers backend refuses video.
All 13 files apply; `pyflakes` reports no undefined names in the results.

## Review: harden_dist.py against this fork

All six files differ from a7fd2e1 (`bootstrap.py` NPU init and EPLB warmup;
`network.py` the ZMQ peer allowlist and source-IP pin; `disagg_service.py` the
Rust-server bootstrap helpers; large PD/CED changes in `decode.py` and
`common/conn.py`). Every edit applies unchanged: each AST anchor and text edit
is found exactly once. The edited lines have the same meaning:
`_resolve_dist_init_method`, `init_parallel_runtime`,
`_launch_subprocesses -> server_args.resolve_once()`, `get_local_ip_auto`,
`bind_port`, the bootstrap server `host=`, decode's
`NetworkAddress(req.bootstrap_host, …)` and prefill's
`register_to_bootstrap`. Every field `_refuse_non_local_listeners` reads exists
(`nnodes`, `node_rank`, `dist_init_addr`, `gated_launch_port`,
`elastic_ep_backend`, `moe_a2a_backend`, `weight_cache_mode`,
`remote_instance_weight_loader_start_seed_via_transfer_engine`,
`kv_events_config`, `forward_pass_metrics_ipc_name`,
`SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE`).

Pair launch: `recipes/deepseek-v41/launcher/launch.py` gives every worker
`--host 127.0.0.1`, its own `--nccl-port` and bootstrap port, and no
`--dist-init-addr`, `--nnodes`, kv-events, forward-pass-metrics IPC, NIXL or
elastic EP, so the refusals do not trigger. Prefill and decode run in one pod
(`sglang-pair`) or one container (docker recipe), so loopback bootstrap,
stores and local IP reach each other. Not covered by a GPU run yet: Mooncake
with `get_local_ip_auto` = 127.0.0.1 (intra-node NVLink and RDMA handshake on
loopback). The first GPU boot of the engine image is that test. Listeners that
the fork adds outside these six files (the live metrics sidecar, the Engram
holder) are not part of this policy.

## Simulator

The simulator's hooks were checked statically against this fork: every hooked
module and class exists, with the same methods as at a7fd2e1 (the generic
host-pool hook now matches 15 classes instead of 12). One import broke: the
CPU allocator imports `get_num_new_pages` from `sglang.srt.utils`, which
upstream #48781 moved to `sglang.srt.mem_cache.utils` (same signature).
`sglang-simulator-fork-imports.patch` changes that import. A CPU run of the
simulator on the built image (`confidential/tests/helpers/smoke.py`) has not
been done here; it needs the image.

## Tests

`python3 -m pytest confidential/tests/helpers` (no GPU, no network, no
SGLang import; pytest, fastapi, httpx, pillow; the two ASGI tests skip without
fastapi/httpx): 174 passed (wait-for-model, fetch-model, server output and
signals, HTTP/media/listener policy against this checkout's source, simulator
parser no-op, pair supervisor/diagnostics/log and snapshot delivery against
this checkout's `pair_progress` and `pair_nccl_diagnostics`).

## pair_supervisor.py: parallelStart (2026-11-23)

`pair_supervisor.py` (`/usr/local/bin/sglang-pair`) is now `db3f44ba…64021128`
(was `51769868…40ddb80a5`): the optional config key `parallelStart` starts
prefill and decode together. Without the key the behavior is unchanged. See
`docs/confidential-changes.md`.

## pair_supervisor.py: several prefill workers (2026-12-04)

`pair_supervisor.py` (`/usr/local/bin/sglang-pair`) is now `9db7059b…08f71a47`: a
pair is one decode worker and one or more prefill workers (at most 8 workers).
Workers of one role number their ranks apart (`SGLANG_PAIR_RANK_BASE`), so
two prefills write `prefill-0.json` and `prefill-1.json`. A role with one
worker behaves as before. See `docs/confidential-changes.md`.

## Pair events: the model gate, readiness and late compiles

A failed pair candidate must be diagnosable from its telemetry alone.
`sglang-pair` discarded the model gate's output and reported neither a
worker's readiness nor a compile after it. Now:

- `fetch_model.py` (`fetch`) writes fixed JSON events to stdout:
  `model_fetch_started`, `model_fetch_retry`, `model_fetch_complete`,
  `model_fetch_failed` (the manifest file, the model server's host name, the
  attempt, a fixed error class, the HTTP status, and expected vs got size and
  SHA-256). It retries a download up to 3 times (not a 4xx other than 408 and
  429). Free text stays on stderr.
- `wait_for_model.py` writes `model_verified` (files, bytes, time) and
  `model_check_failed` (a fixed error class; the manifest or argv file name;
  expected vs got size and SHA-256) before its `worker_exit`. A file found on
  disk that the manifest does not list is reported without its name.
- `pair_supervisor.py` reads the gate's stdout (stderr stays discarded) and
  forwards only those six events, re-checked field by field, as role `pair`.
  It emits `worker_ready` per role (`load_seconds` since the supervisor
  started, `gpus`). It forwards a worker's `jit_compile` (`kernel`,
  `duration_ms`) only once that role is ready, and never a worker's own
  `worker_ready` or gate event.
  With `parallelStart`, `monitor()` reports each worker's readiness.
  `pair_supervisor.py` is now `0e87f5f6…550389b7`.
- `sglang/srt/utils/pair_progress.py` `compile_event` sends one `jit_compile`
  per Triton compile that is not a cache hit, from the existing Triton
  listener (`triton_load_watch.py`): the kernel's function name and the
  compile time only.

## Upstream merge to 4a8d6c4701 (2026-12-04)

The three build-time policies were re-reviewed against fork main merged with
upstream `4a8d6c4701`, and every pin moved to the merged files.

- `harden_media.py`: upstream #51738 replaced `_assert_media_url_allowed`
  with `check_remote_media_url`/`validate_remote_media_url`, fetched through
  `open_remote_media`, and added a local-file allowlist
  (`_open_local_media_file`, `check_local_media_file`, `read_local_media_file`,
  `local_media_decoder_source`, `is_local_media_path`). All are now stubs that
  raise the inline-only error (`is_local_media_path` returns False). The
  loader edits (`load_audio`, MiMo-V2, MiMo-Audio, MOSS-VL, Inkling,
  `audio_from_video`, `VideoDecoderWrapper`) are re-anchored on the new code
  with the same result: inline media only, FFmpeg input through
  `inline_media_container`. New upstream model Inkling2 read caller-named paths
  and `urlopen`ed URLs in `inkling2/image_processing.py` `_load_image_bytes`;
  it and `inkling2/processor.py` `_resolve_image` are now inline-only.
  The inline decoders charge upstream's per-request media byte budget
  (`charge_base64`, and `charge_media_buffer` for raw bytes where upstream
  charged them).
- `harden_http.py`: the decorator allowlist is unchanged (upstream's new
  routes, among them `/unified-cache/external-linker`, are removed by it).
  Upstream registers Cohere `/v2/embed` with `app.router.add_api_route`, which
  the decorator walk did not see; it is removed, and any other
  `add_api_route` or unknown `include_router` now fails the build. The
  launcher guard no longer reads `server_args.smg_grpc_mode` (upstream removed
  the field; the guard would have raised AttributeError at every boot).
- `harden_dist.py`: edits unchanged and still apply; every refused field
  still exists. Upstream's only new network-facing argument,
  `weight_cache_transport`, belongs to `weight_cache_mode="daemon"`, which is
  already refused.

## Upstream merge to 5726ab3906 (2026-12-05)

- `harden_dist.py`: upstream #55446 (overlap decode loop phase tracing)
  changed `srt/disaggregation/decode.py`; the decode bootstrap edit still
  applies once, and its pin moved to `578ae510…6b6ad67e`. No other pinned
  file (http, media, dist) changed.

## Upstream merge to 6c383e7e85 (2026-12-06)

- `harden_dist.py`: upstream #53826 (typed PD control messages) changed
  `srt/disaggregation/common/conn.py` and `decode.py`, and #55518 (pushed
  counts in /v1/loads) changed `srt/entrypoints/engine.py` (shm unlink only).
  The conn and decode bootstrap edits and the engine listener guard still
  apply once; no new listener or network argument. Pins moved for engine,
  decode and conn.
- `harden_http.py`: #55518 added only a shm unlink to
  `srt/entrypoints/http_server.py`; no new route. `http` pin moved.
- `harden_media.py`: no pinned media file changed.

## Upstream merge to fe7807659c (2026-12-07)

- `harden_media.py`: upstream #46123 (JPEGs decoded on GPU with torchcodec, EXIF
  orientation applied by the loader instead of `smart_to_rgb`) added
  `apply_exif_orientation` to `load_image` and `_load_image`; processors pass
  it (`base_processor`, `media_artifacts`, the encoder preprocessor). The
  hardened `load_image` takes the argument and applies the orientation the
  same way (PIL images through `_apply_exif_orientation`, inline bytes through
  `_load_image`); without it every image request would raise TypeError.
  #55425 (bounded decoded audio and video) changed `load_audio`,
  `VideoDecoderWrapper` and `decode_audio_container`: the text edits still
  apply once; the decoded-byte checks are upstream's and stay. Pins moved for
  `media_io.py` `a6381fdd…5a64ed98`, `video_decoder.py`
  `e3faa20f…54ecf909`, `audio_from_video.py` `5adc7bbb…cf237f15`.
- `harden_http.py`: #54329 loads plugins in multi-tokenizer HTTP workers
  (`load_plugins()` in `init_multi_tokenizer`); no new route. `http` pin moved
  to `1314022e…a621c665`.
- `harden_dist.py`: #45776 (bidir_prefix_len) changed the decode prefix match in
  `srt/disaggregation/decode.py`; #54389 bumped the FlashInfer version check in
  `srt/entrypoints/engine.py`. No listener or network change; the decode
  bootstrap edit and the engine guard still apply once. Pins moved for engine
  `7862f8de…2f6d7305` and decode `8fef751a…f5c0e5e4`.

## Upstream merge to 83f2bd6a54 (2026-12-08)

- `harden_dist.py`: upstream #53950 (versioned Mooncake control-plane wire
  format) and #50958 (PP prefill early send) changed
  `srt/disaggregation/common/conn.py`; #52417 (DeepSeek-V4 decode row state
  reset after the previous forward, replacing the fork's own ordering) changed
  `srt/disaggregation/decode.py`; #51605 (attention-TP push all-gather) added
  a symmetric-memory init to `srt/distributed/bootstrap.py`. No new listener,
  bind or network argument; the conn and decode bootstrap edits still apply
  once. Pins moved for bootstrap `268ed969…70912ab7`, decode
  `6836cf6e…45dab458` and conn `195105c0…9a1460f0`.
- `harden_http.py`: #51364 (Nemotron Decision) changed the `/v1/decisions` and
  `/v1/systemone` handlers and added an OpenAPI hook in the lifespan; both
  routes are still removed by the allowlist, the hook only edits the schema.
  `http` pin moved to `0a19460c…d5f12fac`.
- `harden_media.py`: no pinned media file changed.

## Upstream merge to e27e2328d7 (2026-12-09)

- `harden_dist.py`: upstream #56125 (reclaim evictable radix pages before
  decode preallocation) changed `srt/disaggregation/decode.py`; a DP prefill
  rank fix (`CommonKVManager.prefill_dp_rank`) changed
  `srt/disaggregation/common/conn.py`; the external checkpoint API added
  `Engine.checkpoint_prepare/restore/state` to `srt/entrypoints/engine.py`
  (in-process calls only). No new listener, bind or network argument; the
  edits still apply once. Pins moved for engine `0a1a20bf…dea9442c`, decode
  `6829d953…0402065a` and conn `029e4a80…9b4b3127`.
- `harden_http.py`: new `/checkpoint/prepare`, `/checkpoint/restore` and
  `/checkpoint/status` routes are not serving handlers and are removed by the
  allowlist (checked in the hardened copy). With the routes gone,
  `--checkpoint-prepare-on-startup` cannot reach its own route and the worker
  exits at startup (fails closed). #55774 caps torch intra-op threads in the
  tokenizer process (no network change). `http` pin moved to
  `4dfd679e…2803fd67`.
- `harden_media.py`: no pinned media file changed.

## Upstream merge to 17f7565022 (2026-12-11)

- `harden_dist.py`: `srt/distributed/bootstrap.py` gained the LM-head VP
  all-to-all prewarm and the elastic Mooncake EP flag (needs an elastic EP
  backend, which the launcher already refuses); `srt/entrypoints/engine.py`
  calls `configure_torch_cuda_env` and pins sglang-kernel 0.4.12;
  `srt/disaggregation/decode.py` holds launched steps in `InflightSteps`
  (#55139) and ranks with the schedule planner (#51667);
  `srt/disaggregation/common/conn.py` guards PD control-message parsing,
  pairs each PP prefill stage of an SWA hybrid with its decode layers (#56706)
  and passes a listen backlog to the bootstrap `TCPSite` (same host). No new
  listener, bind or network argument; the edits still apply once. Pins moved
  for bootstrap `e83a2ad9…387294ac`, engine `f2c3f5a2…e07f1c9c6`, decode
  `8e6f38f4…7c1e93` and conn `761f3cb6…a3278b83`.
- `harden_http.py`, `harden_media.py`: no pinned file changed.

## Upstream merge to f268bb8803 (2026-12-14)

- `harden_dist.py`: `srt/entrypoints/engine.py` only bumps the FlashInfer
  version check to 0.7.7 (#56906); `srt/disaggregation/decode.py` reads the
  running-request limit through `get_max_running_requests()` (#57834, runtime
  cap); `srt/disaggregation/common/conn.py` adds `awaits_dequeued_chunk` (#56602,
  free an aborted prefill's KV after its transfer drains). No new listener, bind
  or network argument; the edits still apply once. Pins moved for engine
  `baa44ce2…9de03b`, decode `9aeac819…1339` and conn `11744ff4…afce219`.
- `harden_http.py`: `http_server.py` gained one comment line (a
  `/set_internal_state` example for `max_running_requests_cap`). No new route.
  Pin moved for `http` `5c99d31f…60f0`; `launch` unchanged.
- `harden_media.py`: `srt/utils/video_decoder.py` stops pinning decoded frames
  and pins the torchcodec CUDA device per thread (#52205); `mimo_v2.py` wraps
  its processor call in `cpu_only_media_tasks` for audio/text-only requests.
  Neither touches the replaced URL/path loaders; the edits still apply once.
  Pins moved for `video_decoder.py` `e7a05a22…b793` and `mimo_v2.py`
  `bb961f92…f544`.

## Upstream merge to f78d9ce123 (2026-12-15)

- `harden_dist.py`: `srt/entrypoints/engine.py` warns at startup when torch is
  not the tested CUDA build (#57121) and passes `pinned` through
  `load_lora_adapter_from_tensors`; `srt/disaggregation/decode.py` builds the
  PD checksum state payloads through `state_transfer_payloads` (#58162) and
  records the CED boundary row count in `kv_args.ced_boundary_aux_rows`;
  `srt/disaggregation/common/conn.py` refuses a PD peer whose metadata buffer
  layout differs (#51742: prefill registers its row sizes, decode compares
  them, a bad AUX_DATA row fails the room), leaving the CED boundary rows out
  of the comparison. No new listener, bind or network argument; the edits
  still apply once. Pins moved for engine `8d993484…199c3d`, decode `27277318…7f8619` and conn `c35c4248…d34e1d`.
- `harden_http.py`: `http_server.py` returns a LoRA adapter's model card from
  `GET /v1/models/{model}` and factors `_lora_model_card` (#57918; LoRA is
  off in our images). No new route. Pin moved for `http` `0d96a127…951c6c` (the pin was
  already stale after the c91a64dc3a merge); `launch` unchanged.
- `harden_media.py`: `srt/utils/video_decoder.py` adds `decodes_on_cuda` and
  `on_cpu()` (#54445, retry a GPU-OOM decode on CPU; it rebuilds the wrapper
  from the same source through the hardened constructor). The replaced URL/path
  loaders are untouched; the edits still apply once. Pin moved for
  `video_decoder.py` `93f805f0…876519`.

## Upstream merge to f427939291 (2026-12-16)

- `harden_dist.py`: `srt/entrypoints/engine.py` translates renamed LoRA
  kwargs before `reject_removed_kwargs` (#58025) and only defaults
  `CUDA_DEVICE_MAX_CONNECTIONS` and the CuTe DSL log settings instead of
  overwriting them (#58257); `srt/disaggregation/decode.py` adds
  `DecodeReqToTokenPool.register_resident_row_lifecycle` (#55892). No new
  listener, bind or network argument; the edits still apply once. Pins moved
  for engine `eec5c58a…227331` and decode `19798f13…26bba3`.
- `harden_http.py`: `/health_generate` takes its probe rid from
  `TokenizerManager.create_health_check_rid()` and releases it through
  `finish_health_check()`; the manager now refuses a client rid that carries
  the reserved health-check prefix (#58159, kept; a client could otherwise
  make its request look like a probe). No new route. Pin moved for `http`
  `bb58cf48…ef37dd`; `launch` unchanged.
- `harden_media.py`: `srt/multimodal/media_io.py` folds `load_image`'s
  per-scheme string branches into one (#58085). `load_image` is replaced
  whole by the policy, so nothing changes in the image; the edits still apply
  once. Pin moved for `media_io.py` `6b888e43…72b1c8`.

## Upstream merge to bc7a52bfd9 (2026-12-13)

- `harden_dist.py`: `srt/entrypoints/engine.py` sends each scheduler rank its
  arguments over the existing init pipe instead of pickling them with the
  process; `srt/utils/network.py` dropped the unused `resolve_host_port`;
  `srt/disaggregation/decode.py` gives each request a prefill parallel-info
  retry budget (#56462); `srt/disaggregation/common/conn.py` always runs the
  rebootstrap error callback under a per-receiver lock (#51394). No new
  listener, bind or network argument; the edits still apply once. Pins moved
  for engine `da4529bb…0d389d`, network `806bd271…23e5e`, decode
  `89b66d11…d3a18a` and conn `5d4eb696…cb09a23`.
- `harden_http.py`: `http_server.py` parses and renders JSON with meteorjson
  instead of orjson (#57401, unpatched orjson CVEs), returns
  `supports_mistral_common_thinking` from the unhardened `server_info` (the
  hardened one still returns `SERVER_INFO_FIELDS` only) and closes the
  `/metrics` renderer in the lifespan. `launch_server.py` starts the
  env-gated weight page-cache prefetch (local reads in daemon threads) before
  `resolve_once()`; the launcher guard still goes right after the docstring,
  so it now runs before the prefetch too. No new route. Pins moved for
  `http` `b0d6ec9e…4e20` and `launch` `28b97762…8609`.
- `harden_media.py`: no pinned media file changed.
- `confidential/engine{,-cpu}/requirements.{in,lock}`: `orjson==3.13.0`
  replaced by `meteorjson==3.13.0` (upstream's pyproject swap; sglang now
  imports meteorjson at module load). Lock entry from `uv pip compile` with
  the lock.sh flags; both locks equal a fresh compile of their `.in`.

## Upstream merge to c2a1e441bd (2026-12-17)

- `harden_dist.py`: `srt/disaggregation/common/conn.py` now sizes the
  transfer-bytes metric per state component (`_transfer_state_bytes`, #55984).
  Metrics only: no new listener, bind or network argument; the bootstrap
  loopback edit still applies once. Pin moved for conn `3b477be9…10ed68`.
  bootstrap, engine, network, disagg_service and decode unchanged.
- `harden_http.py`, `harden_media.py`: pinned sources unchanged.

## Upstream merge to 7186d906a9 (2026-12-18)

- `harden_dist.py`: `engine.py` reserves a socket for the new
  `--metrics-server-port` (#58549) and coordinates weight-cache snapshots
  (#57978, daemon mode stays refused); `disagg_service.py` allows the fake
  transfer backend (#58015); `common/conn.py` carries the prefill watermark
  policy through bootstrap (#56416) and bounds the rebootstrap connect
  (#49445); `decode.py` takes fork main's cancelled-transfer counter. The
  bootstrap/engine/network/text edits still apply once. Pins moved for
  engine `67a3e295…2f5d`, disagg_service `4f6fd14d…c275`, decode
  `e3ac276b…d790` and conn `1ec974e9…1bfa`.
- `harden_http.py`: `http_server.py` gains the dedicated metrics listener
  (#58549), the `param` field on refusal errors (#59084) and the Epochal web
  search provider (#57385, env-gated like Exa). No new route. The launcher
  guard now also refuses `--metrics-server-port`: it starts a second uvicorn
  listener outside the route allowlist; `/metrics` on the main port is
  unchanged. Pin moved for `http` `62c7a36b…b193`; `launch` unchanged.
- `harden_media.py`: pinned media files unchanged.

## Upstream merge to 758f380d58 (2026-12-19)

- `harden_dist.py`: `decode.py` takes the unified PD decode preallocation
  budgets (#59392; fork's prealloc cap, row quarantine and cancelled-transfer
  counter kept); `common/conn.py` clears the PP local-result status key
  (#56605). The bootstrap/engine/network/text edits still apply once. Pins
  moved for decode `f3628f2f…b1a3` and conn `844912e5…beba`; bootstrap,
  engine, network and disagg_service unchanged.
- `harden_http.py`: `http_server.py` creates the native web search backend for
  `web_search_options` on `/v1/chat/completions` (#57386). No new route; the
  backend stays off unless `SGLANG_WEB_SEARCH_PROVIDER` is set, and the chat
  handler refuses it under PD. Pin moved for `http` `7616cce5…1f14`; `launch`
  unchanged.
- `harden_media.py`: pinned media files unchanged.

## Upstream merge to dbcd43ea55 (2026-12-20)

- `harden_dist.py`: `engine.py` moves the per-node rank ranges into
  `utils.device.local_worker_rank_ranges` (#58432, no behavior change);
  `common/conn.py` drops late transfer info for rooms already cleared
  (`_closed_rooms`, `_record_transfer_info`; the fork's index log notes the
  received indices after it). The bootstrap/engine/network/text edits still
  apply once. Pins moved for engine `61a8fcb8…2edc` and conn `bf39915e…eb9`;
  bootstrap, network, disagg_service and decode unchanged.
- `harden_http.py`: `http_server.py` hands the web search backend to
  `/v1/responses` too (#57387, native web_search and web_fetch). No new route;
  the backend stays off unless `SGLANG_WEB_SEARCH_PROVIDER` is set. Pin moved
  for `http` `97c7cf40…3f51`; `launch` unchanged.
- `harden_media.py`: `dots_note_omni_video_core/preprocess.py` imports
  torchcodec lazily inside `_make_video_decoder` (#59526); the inline-container
  edits still apply once. Pin moved to `3405dc17…cb6`; other media files
  unchanged.

## Upstream merge to 9900208af4 (2026-12-21)

- `harden_dist.py`: `bootstrap.py` keeps the oneCCL Arc all-reduce path off
  under the XPU monokernels (#49165); `engine.py` sets
  `TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0` on XPU (#58110) and bumps the FlashInfer
  version check to 0.7.8 (#58892); `decode.py` re-bootstraps a retracted PD
  request under a fresh room derived from (room, rid) and settles pending
  results before retraction (#59736); it keeps
  the fork's CED tail path. No new listener; the text edits still apply once.
  Pins moved for bootstrap `e28be8e8…7319`, engine `1c0bd410…f4b6` and decode
  `56f965e9…c1d2`; network, disagg_service and conn unchanged.
- `harden_http.py`: pinned files unchanged.
- `harden_media.py`: `cache/identity.py` renames `_read_media_bytes` to the
  public `read_media_bytes` (now also used by `media_artifacts/base.py`) and
  adds BLAKE3 batch-only identities; the definition replacement follows the new
  name, so every caller gets the inline-only loader. `mimo_v2.py` moves video
  validation into `_validate_video_input` (no I/O change). Pins moved for
  identity and mimo_v2; other media files unchanged.

## Upstream merge to d939836d80 (2026-12-22)

- `harden_dist.py`: `common/conn.py` adds the opt-in `prefill_start` decode
  allocation policy (#50467) and its zero-prefix sends; `decode.py` follows its
  helper; `engine.py` gains the token-map recorder and session
  `attention_eviction`. No new listener; the edits still apply once. Pins moved
  for engine `c4451074…44b4`, decode `1b2620e8…5a15` and conn `3d976344…d7fb`;
  bootstrap, network and disagg_service unchanged.
- `harden_http.py`: `http_server.py` parses JSON with `loads_json` (#58043) and
  starts the token-map recorder (#56395). `--speculative-token-map-record`
  dumps finished requests to disk, so it joins the refused settings. No new
  route. Pin moved for `http` `0393bcfd…cddf`; `launch` unchanged.
- `harden_media.py`: `media_io.py` pins HTTPS media targets through CONNECT
  proxies (#57698, merged with d3297a1dd9). The hardened file still replaces
  `get_mm_http_session` and every remote fetch, so the proxy path is
  unreachable. Pin moved to `4bb10c28…85b2`; other media files unchanged.

## Upstream merge to 215710f142 (2026-12-23)

- `harden_dist.py`: `common/conn.py` gains CP-TP group sharing with the DSA
  cache layer split (bootstrap info field, registration count, CP-paired
  receivers); `decode.py` matches prefixes with `PrefixMatchMode.PREFILL`. No
  new listener; the edits still apply once. Pins moved for decode
  `969d9487…f947` and conn `b360bc89…c8d6`; other files unchanged.
- `harden_http.py`: `http_server.py` allows VLM warmup under encoder SWA
  replay on CUDA. No new route. Pin moved for `http` `24cafceb…d19e`;
  `launch` unchanged.
- `harden_media.py`: no pinned media file changed.

## Upstream merge to fe7e78dd89 (2026-12-24)

- `harden_dist.py`: `common/conn.py` lets a prefill engine deregister its ranks
  on a role switch (#57871): a generation header on the bootstrap server's
  replies and a `DELETE /route` on that same server, which stays on loopback.
  `decode.py` moves preallocation pricing to `mem_cache/decode_prealloc.py`
  (#60927 to #60932). No new listener; the edits still apply once. Pins moved
  for decode `1383a856…1880` and conn `de6a75c7…90bd`; other files unchanged.
- `harden_http.py`: `http_server.py` widens the joint-schema warmup check to
  more architectures. No new route. Pin moved for `http` `f35e58b7…7210`;
  `launch` unchanged.
- `harden_media.py`: no pinned media file changed. DeepSeek-V4.1 images now go
  through `media_artifacts/base.py` (#58559), which reads inputs with the
  hardened `read_media_bytes` and `media_io` loaders.

## Upstream merge to fceeea9e1d (2026-12-25)

- `harden_dist.py`: `srt/entrypoints/engine.py` shuts the shared-memory feature
  writer down with the engine (#59345); `srt/disaggregation/decode.py` picks the
  forward stream for resident KV admission by the decode loop's overlap mode
  (#60779). No new listener, bind or network argument; the edits still apply
  once. Pins moved for engine `ec9a1c98…bc7bb` and decode `73186170…9e46`;
  other files unchanged.
- `harden_http.py`: `/abort_request` takes its own strict body model (#58580);
  the allowlist still removes the route. No new route. Pin moved for `http`
  `fab6e78d…9c5a`; `launch` unchanged.
- `harden_media.py`: `processors/inkling.py` always tries the Rust image
  processor first (#60271 removed its switch). It reads inputs through the
  hardened `inkling/image_processing.py` `_load_image_bytes`. Pin moved for
  `inkling.py` `48d6b09e…c343`.

## Upstream merge to 65af15c860 (2026-12-27)

Also covers the merges to acdd459769 and b6d3af7c5f, which moved pinned files
without a re-pin.

- `harden_dist.py`: `srt/disaggregation/decode.py` picks its device module for
  the deferred destination publish (#50829) and can order the merged batch
  longest KV first (#37208); `srt/disaggregation/common/conn.py` stamps when a
  room's transfer finished. No new listener, bind or network argument; the
  edits still apply once. Pins moved for decode `0b2d7aab…1002` and conn
  `6e150f43…c066`; other files unchanged.
- `harden_http.py`: `http_server.py` and `launch` unchanged.
- `harden_media.py`: `processors/mimo_v2.py` takes its resize arithmetic and
  `smart_nframes` from shared modules (#58842); its input readers are the same.
  Pin moved for `mimo_v2.py` `cf154936…fd4c`.

## Upstream merge to fa668c4513 (2026-12-28)

- `harden_http.py`: upstream removed the deprecated aliases `/get_model_info`,
  `/get_server_info` and `/get_remote_instance_transfer_engine_info` (#62110).
  The first two were served here, so they leave the allowlist and the tests;
  `/model_info` and `/server_info` stay. No new route. Pin moved for `http`
  `eaffbae4…8b63`; `launch` unchanged.
- `harden_dist.py`: `srt/disaggregation/decode.py` gains the optional decode
  admission cap (#54634, off by default), which only picks how many waiting
  requests join a batch. No new listener, bind or network argument; the edits
  still apply once. Pin moved for decode `f095f05a…8e64`; other files
  unchanged.
- `harden_media.py`: no pinned media file changed.

## Upstream merge to 9adc3120b8 (2026-12-29)

- `harden_http.py`: `http_server.py` gains a catch-all exception handler that
  returns 500 with `Connection: close`. No new route. Pin moved for `http`
  `9d4779d3…8440`; `launch` unchanged.
- `harden_dist.py`: `srt/disaggregation/decode.py` follows the scheduler's
  `draft_worker` -> `spec_worker` rename and reuses its `is_fake` flag;
  `srt/disaggregation/common/conn.py` gates the DSA cache-layer-split fan-out on
  CP-TP group sharing. No new listener, bind or network argument; the edits
  still apply once. Pins moved for decode `38a3af8f…32e8` and conn
  `e38ec350…52e2`; other files unchanged.
- `harden_media.py`: no pinned media file changed.

## Upstream merge to 7db4ad38f3 (2026-12-31)

- `harden_http.py`: `http_server.py` renames its HTTPException handler
  (`http_exception_handler`). No route change. Pin moved for `http`
  `fc8fd6eb…a403` -> `01a3cd28…6375`; `launch` unchanged.
- `harden_dist.py`: `decode.py` and `conn.py` carry KV canary labels with the
  KV pages (off unless `--kv-canary`), and decode aborts the requests of a peer
  whose state entries can never pair instead of raising. No new listener, bind
  or network argument. `bootstrap.py` only names the CPU shared-memory segment
  per PP stage and turns off oneCCL's Arc all-reduce with attention DP. Pins
  moved for bootstrap `e28be8e8…7319` -> `48f053c8…6bd3`, decode `1e0a1d66…6ed1` ->
  `dfcf227d…200e` and conn `ff1b7aa3…98c0` -> `674be08f…0dba`.
- `harden_media.py`: no pinned media file changed.

## Upstream merge to 5cbb67d2e5 (2027-01-01)

- `harden_http.py`: the CORS middleware no longer allows credentials with a
  wildcard origin (#62827), and the tensor-dump exit passes its exit code. No
  route change. Pin moved for `http` `01a3cd28…6375` -> `3e65909a…b717`; `launch`
  unchanged.
- `harden_dist.py`: `decode.py` gains the KV-poll stage timers (fork #135), a
  non-blocking metadata readback (#62908), a commit fast path that reads only
  the needed scalars (#63330, kept off with a CED split) and admission that
  holds back full windows without a retraction backup (#62898). No new
  listener, bind or network argument. Pin moved for decode `dfcf227d…200e` ->
  `b57ae6bc…70af`; other files unchanged.
- `harden_media.py`: `multimodal/cache/identity.py` snapshots videos as well
  (#62831). It reads them through `get_video_bytes`, which is inline-only here.
  Pin moved for it `8b4dab42…b899` -> `872d3450…942d`.

## Upstream merge to 76b9c59e84 (2027-01-02)

- `harden_http.py`: no pinned file changed.
- `harden_dist.py`: `engine.py` waits for follower schedulers by polling and
  exits non-zero when one dies (#63416); `decode.py` moves the deferred-release
  decision into a method (#63561). No new listener, bind or network argument;
  the edits still apply once. Pins moved for engine `ec9a1c98…c7bb` ->
  `80b7642a…5e45` and decode `b57ae6bc…70af` -> `ad675820…2fe6`.
- `harden_media.py`: no pinned media file changed.

## fetch_model.py: files up to 64 MiB are verified in memory

- A file of at most 64 MiB (`CHUNK`) is downloaded to memory, checked against
  the manifest there, and only then written to disk. All such files together
  hold at most 1 GiB (`MEMORY`) at once.
- A larger file is still written range by range and checked once it is
  complete. A retry of a range asks only for the bytes that are missing, so no
  attempt overwrites the bytes of another.
- The command line, the events and the manifest format do not change.
