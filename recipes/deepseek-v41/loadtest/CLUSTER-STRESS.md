# Stress-testing a candidate cluster

`cluster_stress.py` runs every check from outside the cluster, through the
gateway, the way a customer reaches it, and writes one report. Exec into pods
is off on a C8s cluster, so nothing here needs a shell on a node: requests go
through the gateway with an API key, server counters come from Prometheus,
and faults go through the control plane.

## What you need

- The gateway URL (or the local TEErminator URL that forwards to it), and
  `--ca-cert` if its certificate chains to a private CA.
- A test API key with raised limits, in an environment variable (default
  `STRESS_API_KEY`). The gateway's per-key rate limit and token budget would
  otherwise turn the load phases into 429s. The key is never put on a command
  line or in a result file.
- Read access to the Prometheus the cluster remote-writes to, and label
  matchers that select the workers (and the router) of this deployment.
- For the fault phase, a command that injects the fault through the control
  plane (a kubeconfig minted with the operator key).
- For the toolburst phase, `--health-url` (a worker URL the pair supervisor
  probes, for example `/v1/models` through a port-forward) or
  `--health-checked-by` (how you check the worker restarts yourself, for
  example the cluster's restart counts): without one it refuses to start.
- Python 3.10+ with `aiohttp`; the load phase also needs `tokenizers` with
  `--oracle`. Any machine with network access to the gateway works.

## Phases

| Phase | Tool | Passes when |
|---|---|---|
| func | `func_tests.py` | Tool calls (11 cases x 10), API features (JSON schema, stop, max tokens, thinking, unicode, history), needles up to the context length, over-context prompt gets a 4xx, a storm of client disconnects leaves the server healthy. `t_logprobs`, `t_logprobs_stream` and `t_min_p` check the declared behavior: a parameter in `--unsupported-params` must get a clean client error (4xx other than 408/429 with an error body, or a 200 stream that holds only a 4xx error event), never a 5xx, a dropped connection or a timeout, and the server must answer the next request; any other parameter must work. Served logprobs must be well formed: one entry per completion token (a stream may carry fewer), each a finite logprob <= 0 with 3 alternatives in descending order and none above the chosen token's, and under greedy decoding the chosen token is the best alternative. Only `--known-failures` may fail. |
| needles | `needles.py` | Every one of the fixed long-prompt recall cases (default: the 64 cases that caught the CED tail-graph bug, 14K-60K tokens) returns its code. |
| load | `oracle_scorecard.py` | Realmix agent traces at `--sessions` in flight; in the measured window: 0 failed requests and KV-transfer failures, prefix hit and output share inside the dataset's bands, TTFT p50 at most 3 s, 0 retractions. Reports served TPM per GPU. |
| overload | `overload.py` | 64 to 512 clients of short requests (drawn from the same sampler set as soak, minus `--unsupported-params`), then a burst: only 429s refuse the excess (no 5xx, connection errors or wrong answers), and a request succeeds within 2 minutes afterwards. The report says whether any step was refused at all (`shed`); if none was, the levels never reached capacity and the refusal path is untested (`--require-shed` makes that a failure). `--shed-codes` names the error codes of a capacity shed (the gateway's `inference_capacity`): then only those count, so a 429 of a per-address cap or of the key's own limit does not prove a shed. Each step lists its 429 codes (`codes_429`). |
| toolburst | `tool_burst.py` | `--bursts` bursts (default 3) of `--burst-size` requests (default 50) from idle, each started within `--ramp-s` (5 s). Every request has `--tools` (40) tool schemas the server has not seen (each a new function name and random typed parameters, `strict`, `tool_choice` required for 9 in 10 requests and the first by name for the rest, so the server compiles a new grammar for the set and the answer follows it; a named `tool_choice` may compile only the named function, so it stays a small share) and a 32K-120K token prompt that starts with a random nonce (no prefix cache holds it). No 5xx, connection error, other 4xx or timeout; every tool call of a 200 names one of the request's functions (the requested one under a named `tool_choice`) with arguments that are a JSON object holding its required keys and following its strict schema (types, enums, `maxLength`, `maxItems`, no undeclared keys, at every level); a 429 counts as a refusal only with one of `--shed-codes` (default `prefill_busy`, `rate_limited`, `inference_capacity`: the router's prefill admission, the gateway's mapping of an upstream 429, a full gateway queue or slot; any other 429 fails, `--shed-codes ''` accepts all); every burst completes at least `--min-ok-per-burst` requests (default a tenth of the burst, at least 2; one 4-GPU DeepSeek-V4.1 pair completed 8-12 of 50); names and nonces come from `--seed`, new each run (a rerun with the same seed meets warm caches); a request succeeds within `--recover-s` afterwards. The run needs `--health-url` or `--health-checked-by` (see "Tool-schema bursts" below): with `--health-url` (no key is sent to it) every poll must answer 200 within `--health-max-s` (0.5 s: the pair supervisor's timeout for a warm worker), and a run without a recorded poll fails. |
| soak | `soak.py` | Mixed traffic (short chat, 6K-80K prompts, tool calls, thinking, full and dropped streams) at `--sessions` for `--soak-minutes`: 0 failed requests and healthy at the end. Per-minute latency and 429s show drift. |
| fault | `fault.py` | Load at 16 clients, then `--fault-cmd` (for example deleting a worker pod): the endpoint recovers (60 s with no failures at 90% of baseline throughput) within an hour, and `--check-cmd` exits 0. Reports the requests lost and the time to recover. |

## Running it

```sh
export STRESS_API_KEY=...        # test key, raised limits
export PROM_TOKEN=...            # if Prometheus needs a bearer token
python cluster_stress.py --url https://GATEWAY --context-length 131072 --sessions 32 \
    --dataset oracle-realmix-256-r36-m3-modeled-long25-38k-v3.json \
    --gpus 8 --gpu-model B200 --topology "2 pairs, 1P TP2 + 1D TP2 each" --image ghcr.io/...@sha256:... \
    --prom-url https://PROMETHEUS --prom-token-env PROM_TOKEN \
    --prom-prefill 'environment="candidate",role="prefill"' --prom-decode 'environment="candidate",role="decode"' \
    --fault-cmd 'kubectl -n inference delete pod inference-pair-0 --wait=false' \
    --check-cmd './check-node-gpus.sh' \
    --health-url http://127.0.0.1:30000/v1/models \
    --require-metrics \
    --soak-minutes 240 --out-dir stress-candidate
```

A colocated (non-PD) deployment passes `--prom-worker` instead of the prefill
and decode matchers. Run a single phase with `--phases needles`, and pass extra
options to one phase with `--<phase>-args "..."`, for example
`--overload-args "--levels 128,256 --burst 4000"`.

The result directory holds each phase's JSON and log, `report.json`, and
`report.md`, a table for a PR or a release note. The exit code is 1 if any phase
failed.

`report.json` names the suite's source (`suite.commit`, from the checkout or
`$STRESS_SUITE_COMMIT`, and `suite.dirty`). With `--prom-url` (or the direct
`--metrics-*` URLs) each phase's result holds `metrics`: the server's window
over that phase (TTFT and ITL quantiles, served tokens, KV use, preemptions,
router non-2xx, KV-transfer failures), read after the run at the recorded phase
boundaries once `--prom-lag-s` has passed. `metrics.errors` lists any window
that could not be read; `--require-metrics` makes that a failure.

Every model behavior is an option (`--context-length`, `--thinking-kwarg`,
`--thinking-default`, `--known-failures`, `--unsupported-params`). A validation
(confidential-inference-internal `bin/validate-deployment --stress`) passes each
one from the release recipe and the environment's `validation.yaml` and uses no
profile, so the same suite validates any model.

## Profiles

`--profile` sets the defaults for one kind of deployment. Any option on the
command line still wins over the profile.

| Profile | For | Phases | Settings | Run time |
|---|---|---|---|---|
| (none) | the tools' own defaults | all (toolburst needs `--health-url` or `--health-checked-by`) | 131072 context, 32 sessions, 60-minute soak | hours |
| `qwen-short` | a 1-GPU Qwen3.5-0.8B staging deployment (`recipes/qwen35-0.8b`) | func, needles, overload, toolburst, soak | 262144 context; func with 4 trials, needles up to 253952 tokens (context - 8192); needles phase at 16K-240K tokens, calibrated on the served tokenizer; overload at 16-128 clients (30 s steps), burst 500; toolburst: 2 bursts of 16, 8K-48K prompts (needs `--health-url` or `--health-checked-by`); 8 sessions, 5-minute soak, prompts up to 48K | about 15-20 minutes (estimate; not yet run on staging) |
| `dsv41-full` | DeepSeek-V4.1 PD with DSpark | all (load needs `--dataset`, fault needs `--fault-cmd`, toolburst needs `--health-url` or `--health-checked-by`) | 131072 context, 32 sessions, 240-minute soak | about 5 hours |

`qwen-short` leaves out the load phase: its realmix dataset and bands are
DeepSeek-V4.1 traces. Qwen3.5-0.8B has no speculative decoding, so it serves
logprobs and min_p, and `t_logprobs` and `t_min_p` require that. The 0.8B model's tool-call and reasoning accuracy was not measured
before this profile was written: add `--known-failures` for any case the first
staging run shows to be a model limit, not a serving fault.

## Running from the engine image

The engine image (`ghcr.io/confidential-dot-ai/confidential-sglang/engine`)
carries this directory at `/opt/sglang/recipes/deepseek-v41/loadtest`, and its
Python environment (`python3`) has every dependency of the tools (aiohttp; and
tokenizers for `--oracle`). It does not carry the realmix dataset or kubectl:
mount a dataset for the load phase, and give the fault phase a command that
exists in the container. The image runs as uid 1001 with a read-only `/opt`, so
write results to a mounted directory.

```sh
mkdir -p out && chmod 777 out
IMAGE=ghcr.io/confidential-dot-ai/confidential-sglang/engine@sha256:...

# Qwen3.5-0.8B staging, ~15-20 minutes
docker run --rm -e STRESS_API_KEY -v "$PWD/out:/out" --entrypoint python3 "$IMAGE" \
    /opt/sglang/recipes/deepseek-v41/loadtest/cluster_stress.py --profile qwen-short \
    --url https://GATEWAY --api-key-env STRESS_API_KEY --health-url http://WORKER:PORT/v1/models \
    --out-dir /out/qwen-short

# DeepSeek-V4.1, full profile (load phase with a mounted dataset)
docker run --rm -e STRESS_API_KEY -e PROM_TOKEN -v "$PWD/out:/out" -v "$PWD/data:/data-in:ro" \
    --entrypoint python3 "$IMAGE" \
    /opt/sglang/recipes/deepseek-v41/loadtest/cluster_stress.py --profile dsv41-full \
    --url https://GATEWAY --dataset /data-in/oracle-realmix-256-r36-m3-modeled-long25-38k-v3.json \
    --gpus 8 --gpu-model B200 --topology "2 pairs, 1P TP2 + 1D TP2 each" --image "$IMAGE" \
    --prom-url https://PROMETHEUS --prom-token-env PROM_TOKEN \
    --prom-prefill 'environment="candidate",role="prefill"' --prom-decode 'environment="candidate",role="decode"' \
    --health-checked-by 'worker restart counts before and after the run' \
    --out-dir /out/dsv41-full
```

As a Kubernetes Job beside the cluster under test (any cluster that can reach
the gateway; the key comes from a Secret, results go to the pod's log and an
emptyDir — copy `report.md` out of the log, or mount a volume you can read):

```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: cluster-stress-qwen-short
spec:
  backoffLimit: 0
  template:
    spec:
      restartPolicy: Never
      securityContext:
        runAsUser: 1001
        runAsGroup: 1001
        runAsNonRoot: true
        seccompProfile: {type: RuntimeDefault}
      containers:
        - name: stress
          image: ghcr.io/confidential-dot-ai/confidential-sglang/engine@sha256:...
          command: ["python3", "/opt/sglang/recipes/deepseek-v41/loadtest/cluster_stress.py"]
          args: ["--profile", "qwen-short", "--url", "https://GATEWAY",
                 "--api-key-env", "STRESS_API_KEY", "--health-url", "http://WORKER:PORT/v1/models",
                 "--out-dir", "/out/qwen-short"]
          env:
            - name: STRESS_API_KEY
              valueFrom: {secretKeyRef: {name: stress-api-key, key: key}}
          securityContext:
            allowPrivilegeEscalation: false
            readOnlyRootFilesystem: true
            capabilities: {drop: ["ALL"]}
          resources:
            requests: {cpu: "2", memory: 2Gi}
          volumeMounts:
            - {name: out, mountPath: /out}
            - {name: tmp, mountPath: /tmp}
      volumes:
        - {name: out, emptyDir: {}}
        - {name: tmp, emptyDir: {}}
```

The Job needs no GPU. Run it outside the cluster under test (or from any pod
that is allowed to reach the gateway), never on a production cluster.

## Running from the cluster-stress image

`container/build.sh DATASET TOKENIZER_DIR` builds `cluster-stress:<revision>`:
the tools, hash-pinned aiohttp and tokenizers, kubectl, and the realmix
dataset with its MiniMax-M3 tokenizer (`--dataset` and `--source-tokenizer`
default to them). The unit tests run during the build. It runs as uid 1000
and writes results to `/work`:

```sh
mkdir -p out && chmod 777 out
docker run --rm -e STRESS_API_KEY -e PROM_TOKEN -v "$PWD/out:/work" \
    -v "$HOME/.kube/config:/home/stress/.kube/config:ro" \
    cluster-stress:REVISION --url https://GATEWAY ...   # same options as above
```

Mount a CA bundle and pass `--ca-cert` for a private CA, and use
`--network host` when the endpoint is on the machine running the container.

## Long run (days, to a token target)

`long_run.py` is for a run measured in tokens, not minutes: replay the realmix
dataset in a loop at `--replay-concurrency` sessions, with the soak mix at
`--mix-concurrency` and a round of needle checks (one prompt of each
`--needle-sizes`) `--needles-every` minutes after the last round ended, until
`--token-target` prompt + output tokens were served (or `--hours` passed: a run
that `--hours` stopped short of the target did not pass). `--hours` is 168 (a
week) by default and counts from the run's first request, restarts included:
set it above the time that the target needs at the rate you measure (100B
tokens at 350K tokens/s are 79 hours). A 429 of the replay or
of a needle is retried (Retry-After, else backoff); the mix does not retry its
429s. Every 429 is counted, never a failure; every other error is. The run passes
only when no request failed and the token target was reached; `result.json`
records both. Each request is appended to `requests.jsonl` as it ends, a line
of totals goes to `minutes.jsonl` every `--report-every` seconds (a minute by
default), and both logs are fsynced then: a crash of the process loses at most
the line it was writing, a crash of the host what came after the last fsync
that worked. Rerun with the same `--out-dir` and the totals and replay position
continue from what is on disk. Resuming trusts `requests.jsonl`: do not change
the dataset, `--token-target` or the flags of a run in progress; start a new
`--out-dir` instead.
A run that reached its end exits 0 whether it passed or not (`result.json` says
which), so `--restart on-failure` resumes only a crashed run. A load that ends
with an unexpected error crashes the run.
The needle prompts are streamed, so each logs its time to the first token. Nothing
is known to send bytes during a prefill, so size the largest needle so that its
prefill under load ends well inside `--request-timeout` (1800 s) and the idle
timeouts of the path. A replay or needle answer that ended well but
reported no usage adds no tokens: `ok_without_usage` in the totals counts them
(not the mix, which cancels streams on purpose).
With `LONG_RUN_WEBHOOK` set to a Slack incoming webhook, it posts on start, on
the first failure (time, class, status, request id), every `--alert-every`
minutes while failures continue, when nothing succeeded for `--stall-minutes`,
and at the end.

```sh
docker run -d --name long-run --restart on-failure -e STRESS_API_KEY -e LONG_RUN_WEBHOOK \
    -v "$PWD/out:/work" --entrypoint python cluster-stress:REVISION \
    /opt/cluster-stress/long_run.py /opt/cluster-stress/data/oracle-realmix-256-r36-m3-modeled-long25-38k-v3.json \
    --url https://GATEWAY --replay-concurrency 128 --token-target 100e9 --out-dir /work/run1
    # Per deployment, add:
    #   --needle-sizes 32000,256000   the sizes must fit the deployment's context (default 32K, 256K, 1M)
    #   --mix-concurrency 8           replay + mix + 1 needle must stay under the gateway's and the key's limits
    #   --max-429-retries 30          how often the replay and the needles retry one refused request
    #   --replay-concurrency N        128 is an example: more sessions than the deployment's limit of requests in
    #                                 flight add refusals, not tokens. Measure the rate at a few values first
    #   --hours H                     above the time that the target needs at that rate (default 168)
```

`--needle-sizes` must fit the deployment's context (default 32K, 256K and 1M
tokens). The run's concurrency must stay under the API key's own limit, or the
key's 429s are counted as load.

## Tool-schema bursts

The other phases reuse a few tool schemas (their grammars are compiled once and
cached) and prompts that share prefixes. Real agent traffic brings tool
schemas the server has never seen with long prompts no cache holds, and it
arrives in bursts. On 2026-12-24 such bursts took down both replicas of a
production deployment: a decode worker's scheduler compiled a tool-call
grammar on its event loop, the worker answered the pair supervisor's health
check late once, and the supervisor of that time stopped the pair for it (fixed
in #117); its load moved to the other replica, which stopped the same way. A
load test of the same build passed with 32 reused tool sets and mostly cached
prompts. `toolburst` sends that traffic.

- A clean run through the gateway does not show that the workers stayed up:
  a second replica can carry the load while one restarts. So `toolburst`
  (and `cluster_stress.py` when it runs the phase) refuses to start without
  one of:
  - `--health-url`: a URL the pair supervisor probes, for example a decode
    worker's `/v1/models` through a port-forward, polled every second during
    the bursts; one poll that is not 200 within 0.5 s fails the run. Poll
    from close to the worker: a remote port-forward adds its round trip.
  - `--health-checked-by TEXT`: the caller checks the worker restarts and
    readiness over the phase itself (for example the cluster's restart
    counts and probe events) and the result records TEXT. The tool checks
    nothing then; the caller's check is the gate.
- The two signals have different conditions:
  - The `--health-url` poll sees a late answer directly, at any worker
    uptime. It needs no warm pair.
  - A pair stop (a worker restart, a supervisor event, gateway errors) shows
    a late answer only on pairs older than their `startupTimeoutSeconds`, or
    with that value lowered on a staging deployment: before #117 one late
    answer stopped a pair only after that much uptime. A check of restarts
    alone on a fresh deployment passes with the bug present.
- Use a deployment's strict-tool setting as it is in production: a strict
  level decides which requests get a grammar.

## Choices to make per deployment

- **Load bands.** Without Oracle decoding (production workers do not run
  `--oracle-decode`), each turn's history depends on what the model wrote, so
  the prefix hit and output share drift from the dataset's values. Run the load
  phase without `--oracle` and without bands (`--allow-failure` is implied) to
  record the numbers, or on a benchmark candidate started with
  `--oracle-decode` and with the realmix bands (hit 0.93-0.96, output share
  0.030-0.035). `--oracle-decode` lets a request dictate the output, so it must
  never be in a production allowlist.
- **Known failures and rejected parameters.** `t_n2` requires two choices
  (indexes 0 and 1, both finished, streamed and not). PD engines before
  per-sample bootstrap rooms hang on `n > 1` (every sample, plus a prefix
  warmup copy, shared one room): behind a gateway that refuses it
  (confidential-inference #369), pass `n` in `--unsupported-params` and `t_n2`
  requires a clean client error; straight to such a router, `--known-failures
  t_n2`. DSpark serves `min_p` and logprobs; against an older engine (it
  refused both), or a gateway whose recipe still declares them unsupported,
  pass them in `--unsupported-params`. A listed parameter's case then requires a clean
  client error. The soak, overload and fault mixes draw from the same sampler set,
  which includes `min_p`, and `samplers_without` drops a listed sampling parameter
  from it. So a rejected sampling parameter such as `min_p` must be declared for
  the whole run, not only func: without it those load-bearing phases send `min_p`
  and count the clean 4xx as a failed request. Non-sampling parameters such as `n`
  and logprobs are not in the mix (only func exercises them), so they do not affect
  the soak, overload and fault phases.
- **Errors inside a stream.** A streamed request refused after the 200 header
  arrives as an error event in the stream. Every tool here counts that, and a
  stream that ends without `[DONE]`, as a failed request.
- **Fault expectations.** With one replica every request during the reload
  fails, so leave `--max-failed-requests` unset and judge the recovery time.
  With two pairs the router should carry the traffic on the other pair: set
  `--fault-args "--max-failed-requests 0"` (or the in-flight count you accept).
- **Prometheus lag.** The scorecard waits `--prom-lag-s` (60 s) before each
  query, for scrape and remote-write delay. A measured window must not include a
  worker restart: the old pod's series stay visible for 5 minutes and would be
  added to the new one's.

## First run (2026-11-16, 4x B200, one 1P1D pair)

High-RAM 4x B200, prefill TP2 + decode TP2 with DSpark, 131K context, image
`dsv41-pd@sha256:d3a97f8c...` with `--oracle-decode --oracle-commit-len 5`,
through the router with a placeholder Bearer key (`--known-failures t_n2
--unsupported-params min_p`). Every phase passed:

| Phase | Numbers |
|---|---|
| func | 159/160 (the `n=2` case, known on PD) |
| needles | 0 of 64 missed, up to 60,287 prompt tokens |
| load | realmix at 32 sessions, bands enforced: 2.65M served TPM/GPU, hit 0.945, TTFT p50/p99 0.45/0.84 s |
| overload | 512, 1024 and 2048 clients, then 4000 at once: 44-50 completed req/s held, the excess refused with 429 only, 0 5xx or connection errors, healthy 0.4 s later |
| soak | 15 min at 32: 5,485 requests, 0 failed, flat latency per minute |

The fault phase ran only against the fake gateway in `test_cluster_stress.py`.
At 64-256 clients the router queued everything (no 429): its admission cap is
192 in flight plus a queue of 256, so shedding needs more clients than that.

### Burst trials

`burst_trials.py` checks what a sudden step in load does: it opens every
session at once against an idle deployment, several times, and passes only
when no trial has a failure. A deployment that gets more than it can take
must answer 429. Each trial is one short `long_run.py` with no alert and no
needles; arguments that `burst_trials.py` does not know go to it.

```sh
python3 burst_trials.py data/realmix.json --url https://... --model ... \
    --trials 6 --replay-concurrency 116 --mix-concurrency 8 --out-dir burst-$(date -u +%m%d-%H%M)
```

One clean trial proves little: on 2026-12-06 half of such starts had a
failure (confidential-kubernetes issue 2115, and issue 71 here), so the
default is six. Run it while nothing else loads the deployment. The summary
and every failed request are in `<out-dir>/burst.json`.
