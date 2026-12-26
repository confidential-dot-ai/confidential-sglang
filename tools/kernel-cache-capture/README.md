# Kernel cache capture

A pair compiles its kernels (Triton, Inductor, FlashInfer, DeepGEMM, CUDA
graphs) into the plan's kernel cache directory on every cold start: about
1.5 hours with all workers starting together on 4x B300, longer one at a time.
A **seed** is a warm copy of that directory. A deployment fetches it before the
model gate, checks every file against a pinned manifest, and skips most of the
compile (confidential-inference chart, `inference.pair.kernelCache.seed`).

A seed belongs to one engine image (or one set of kernel inputs) and one
launch plan. Its revision is `sha256-<engine image digest>-<plan>`, or with
`--key fingerprint` `sha256-<kernel fingerprint>-<plan>` (below), so that an
image that changes no kernel reuses the seed of the one before. This tool captures a seed on a GPU
builder, with one command or one workflow run, by hand: the image release does
not run it. Its inputs come from the release's chart values (`helm template`,
no running deployment needed) and the plan's model volume.

## Goals and acceptance

The goal: a deployment of a released engine image and plan starts from a seed
instead of a cold compile. Capturing is a manual step before the deployment,
not part of the image release; whoever rolls out a release that enables
`inference.pair.kernelCache.seed` owns it:

1. Capture the seed of each image and plan the release deploys (this tool).
2. Publish it (below) and pin its `manifest.json` in the release's values.
3. Accept it before the deployment rolls out: run the capture again for the
   same image and plan with `--verify-seed <seed.tar> --verify-manifest
   <manifest.json>`, the files and the manifest that are published and pinned
   (the workflow: `verify_run_id`, the run that captured them). The tool
   first checks that `seed.tar` is exactly the manifest's files (paths, sizes,
   SHA-256) and that the manifest is this revision's. The pair then starts
   with the seed unpacked in its kernel cache directory, as a seeded
   deployment does, and runs the same smoke chat; `summary.json` `verify`
   records the pinned manifest's SHA-256 and counts the cache files (those
   the manifest script keeps) that the start and the chat wrote anew or
   changed. This is the cache completeness check: it passes when
   `verify.new_files` is 0. Record the revision, `manifest_sha256` and the
   verify run's `summary.json` with the release. The output of a verify run
   is not published.
4. Accept the deployment path: render the release's values with the seed and
   its pinned manifest and start one pair of it (a staging or canary pool)
   before the rollout. It must log `kernel cache seed` fetched (no
   `failed` or `no source gave it` line), reach ready in about the seeded
   time (minutes, not the cold 1.5 hours) and serve. This checks what the
   completeness check does not run: the chart's fetch, the pinned manifest,
   permissions and file limits.

### Order and ownership

The steps, in order, and who owns each:

1. Engine-keyed captures (`--key engine`, what the chart takes today), by
   hand: the owner of the rollout that enables the seed.
2. The builder (below): one GPU VM owned by the operators who deploy the
   model. Its owner keeps it healthy, keeps the `kernel-cache-builder`
   environment's secrets current, and runs `capture.sh <work> cleanup` after
   a killed or cancelled run.
3. Publish, pin and accept (above), before the rollout.
4. Fingerprint-keyed seeds only after the chart takes a fingerprint revision
   (Migration); until then `--key fingerprint` only compares images.
5. Upkeep of `CACHE_DIRS`, `KERNEL_PATTERN` and `TOOLCHAIN`
   (`guest/fingerprint.py`) and `CHART_ENV`, `CACHE_ENV` and
   `OPTIONAL_CACHE_ENV` (`capture.py`): a pull request that adds a kernel
   package, a compiler or a cache directory to the engine, or changes the
   chart's pair env, updates them, and its reviewer checks that. A capture fails on an unknown
   top-level cache directory, and a verify run with new files means an input
   is missing.

The capture itself checks a cold pair, not the seed: its smoke chat shows the
pair served, and a seed holds what the pair compiled during its start and that
chat. Kernels that only other request shapes compile are not in it.

A seed is captured on one GPU model of the plan's `target.gpu_models` (the
builder's, recorded in `summary.json` `gpus`). The compiler caches key their
entries by GPU architecture, so a seed used on another model of the plan
(B300 and GB300) is correct, but whatever that model compiles differently is
compiled again at start, as expected: one revision serves every GPU model of
the plan. Run the completeness check on the model the seed is deployed to.

### Who is trusted

The builder makes both the seed and its manifest, so it is part of the
seed's supply chain: a deployment runs the compiled files of the seed as
they are, and pinning the manifest only guarantees that the deployment gets
the bytes the builder wrote, not that the builder was honest. Treat the
builder and the `kernel-cache-builder` environment like the image build: an
operator-owned host, root access only for the operators who deploy the
model, and the reviewer of each run checks its inputs (The builder).

## The kernel fingerprint

`guest/fingerprint.py` runs inside the engine image (no GPU, no network) and
prints `{"fingerprint": <64 hex>, "inputs": {...}}`. The fingerprint is the
SHA-256 of the canonical JSON of what produces or tunes the kernels in the
cache:

- the versions of the packages that write each cache directory
  (`CACHE_DIRS`: Triton, torch for Inductor and extensions, FlashInfer,
  DeepGEMM, TileLang and TVM FFI, CUTLASS DSL and QuACK, nvcc and cuda-python
  for the in-tree JIT kernels);
- the GPU architectures torch is built for, and the arch-list variables;
- the Python major.minor;
- the SHA-256 of every kernel source in the sglang package: every C, C++ or
  CUDA file, and every Python file that defines a Triton, TileLang or CuTe DSL
  kernel or calls `torch.compile` (`KERNEL_PATTERN`). Tests and benchmarks are
  left out;
- the plan's fields that decide what is compiled (`PLAN_FIELDS`), from
  `/opt/sglang/layouts/<plan>.json`: each worker's command (flags, CUDA-graph
  shapes) and env, the GPU count and models, and the kernel cache directory.
  A plan changed in these under the same name gets a new seed. The plan's
  source revision (top level, `plan.revision`, `--source-revision` in
  `launch_argv`), `source_env`, `launch_argv`, `target.host_gpus`, the router
  and the plan's descriptive notes are not inputs, so a new release of the
  same plan keeps the fingerprint.

A change to anything else (the pair supervisor, the model gate, fetch-model,
grammar or HTTP code, the source revision) keeps the fingerprint, so the seed
is reused. Diff the
`inputs` of two images to see why their fingerprints differ. A capture fails
when the seed has a top-level entry that is not a directory `CACHE_DIRS` names
(an empty one too), so a new cache gets its packages listed before a seed
relies on it. `CACHE_DIRS` also names SGLang's defaults under
`SGLANG_CACHE_DIR` that the current plans do not fill: `cute_aot` (CUTE AOT)
and `humming` (Humming's cache and temporary files).

`--key fingerprint` keys the seed by it. The default, `--key engine`, keys
the seed by the engine image digest, `sha256-<engine image digest>-<plan>`,
the only form the chart accepts today (below).

### Migration

A deployment gets the seed's bytes through the SHA-256 of its manifest,
pinned in the pair's arguments and so in its allowlist entry, not through its
revision (and trusts the builder that made them, Who is trusted). A revision
only names where the files are served. A revision is published once: its
files never change, and a second capture of a published revision is skipped
(`--seed-url-template`) or is a completeness check, not a new publication.

- Seeds keyed by an engine digest keep working; nothing re-keys them.
- The revision has the same form, `sha256-<64 hex>-<plan>`, so a server that
  serves `<repository>/resolve/<revision>/<path>` serves both.
- The confidential-inference chart today refuses a seed whose revision is not
  `sha256-<engine image digest>-<plan>`. Deploying a fingerprint-keyed seed
  needs the chart to take the fingerprint (or the revision) as a value next to
  the manifest; until then, `--key engine` (the default) is the key to use.
- `scripts/kernel-cache-manifest.py` derives the revision from the digest of
  `--engine-image`; the capture passes `kernel-cache@sha256:<fingerprint>` so
  that it writes the fingerprint revision unchanged.
- No fingerprint-keyed seed is published yet (the chart cannot deploy one).
  A change to the fingerprint's inputs or rules (`CACHE_DIRS`,
  `KERNEL_PATTERN`, `TOOLCHAIN`, `PLAN_FIELDS`) changes every image's
  fingerprint; once such seeds exist, it needs a new capture of each
  deployed image and plan, like a new image.

### Is a seed stale?

The completeness check (a verify run, above) is the measure: new files mean
the seed does not cover this image; capture a new one, and add the input that
changed to the fingerprint. A seeded deployment shows less: the chart's
supervisor drops worker output, and its `jit_compile` events start only after
`worker_ready`, so startup compiles are not visible there; only a ready time
far above the seeded one hints at it.

### Risks

- Autotune results (FlashInfer, DeepGEMM, Triton autotune) are reused for any
  image with the same fingerprint. If a kernel's implementation changed without
  a change to a fingerprint input, the reused tuning can be slower than a fresh
  one (not wrong: compiled code is keyed by its own source in each cache, so a
  changed kernel is compiled again). That is why the tuning libraries'
  versions and the kernel sources are inputs.
- A kernel source outside the sglang package and outside the listed packages
  is not an input. The staleness check above catches it.
- The model is not in the revision (below): a plan name is one checkpoint's,
  and nothing but review enforces that.

### The model

A plan is one model's: its name, flags and Engram holder are written for one
checkpoint (`dsv41-b300-4x-ced-1214` is the 1214 checkpoint's), so the
revision names no model. The capture checks the model the spec's gate pins
(repository, revision, verity root) and records it in `summary.json`
`model`. Another checkpoint needs another plan name and so another seed. The
same checkpoint in a new volume (another verity root) keeps the seed: the
kernels depend on the model's shapes, not on its volume. A new checkpoint
never reuses a plan name: under the same name it would get the same revision
as the published seed of the old one.

## What it does

`capture.py` copies `guest/` to the builder over SSH and runs these phases
(`guest/capture.sh <work> <phase>`), each as root. The copy, `<work>/kit`, is
root-owned: `params.env`, which every phase sources, is readable only by
root, and the pair spec by root and the pair's group. With
`--seed-url-template` (the URL of a seed's `manifest.json`, with
`{revision}`), a seed whose manifest for this revision is published there is
not captured again: the tool saves that manifest and its SHA-256 in the
output. A 404 captures; anything else (an error page, another revision's
manifest, an error status) stops. With `--key engine` this is checked before
connecting to the builder, with `--key fingerprint` after **fingerprint**.

1. **health**: `nvidia-smi` answers within 60 s, Docker answers, the NVIDIA CDI
   spec exists, the model device exists. A driver that hangs at boot fails
   here; restart the builder and run again.
2. **prepare**: map the model volume as a read-only dm-verity device of this
   work directory (`c8s-verity-capture-<work id>`) with the root hash that
   the pair's model gate pins, and mount its EROFS read-only. There is no
   full-disk verity scan: the mapping checks every block read against the
   pinned root, and a bad block is an I/O error that fails the load. Wrong
   verity parameters fail the mount here, before the image pull.
3. **fingerprint**: pull the engine image by digest, compute its kernel
   fingerprint (the seed's name with `--key fingerprint`), and read the plan
   from the image. The
   capture stops unless the plan exists, each worker of the spec runs its plan
   worker's flags (except those the chart sets: model path and name, host,
   warmups) and env (except `CUDA_VISIBLE_DEVICES` and `SGLANG_HOST_IP`, set by
   `sglang-pair`, and with the chart's `HF_HUB_OFFLINE=1` and
   `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false`), and the builder has
   exactly the plan's GPU count and model.
4. **start**: run the pair of the spec in the engine image, as the chart does:
   uid 1001, all capabilities dropped, no new privileges, private IPC and PID,
   64 GiB `/dev/shm`, all GPUs through CDI, its own internal Docker network
   (`kernel-cache-<work id>`: no route out and no published port, so the
   workers, which bind `0.0.0.0` as the chart says, are reachable only from
   the builder itself; nothing in the pair downloads: the model is the local
   volume, and `--verify-seed` unpacks the uploaded `seed.tar` before the
   start), a fresh `/tmp`, the model at the
   gate's path, `/sys/dev/block` and `/sys/devices/virtual/block` read-only so
   the unmodified gate sees the mapping (with `--verify-seed`, the seed is
   unpacked into the kernel cache directory first). `guest/run_pair.py` runs the image's
   own `sglang-pair` and only sends worker and gate output to log files
   (`--no-worker-logs` runs the supervisor unpatched, for an image whose
   supervisor the patch no longer fits).
5. **status** (polled): ready when the supervisor's `/readyz` answers 200.
6. **smoke**: one chat through the image's PD router, run in the pair's
   network namespace (at most 12 tries of 2 minutes).
7. **stop**: stop the pair; it must exit 0 within 10 minutes
   (`STOP_SECONDS`). An idle pair stops in far less; the chart's longer
   shutdown grace is for draining requests, which a capture pair has none of.
8. **snapshot**: `guest/snapshot.py` copies the cache: it leaves out the
   top-level `nv/` (the CUDA cache, the only one the NVIDIA driver keys),
   replaces every symbolic link with its target's bytes, and keeps empty files
   (commit markers). Then the framework's `scripts/kernel-cache-manifest.py`
   writes `manifest.json`, both in the engine image with no network. The
   manifest leaves out run-time state (locks, logs, pid files; a seeded
   `torch_extensions/<name>/lock` hangs a worker, a read-only
   `flashinfer_jit.log` fails the FlashInfer import), so use a framework
   release that has confidential-dot-ai/confidential-inference#532.
   Only regular files inside the seed tree go into `seed.tar`: a manifest path
   that is absolute, has a `.` or `..` part, starts with `-` or goes through a
   link stops the capture.
9. **logs**, **cleanup**: archive the phase logs and the supervisor's records,
   remove this capture's containers, unmount, remove this work directory's
   mapping, and delete the spec and parameters from the work directory. Every
   cleanup step runs even when one fails; a failed cleanup makes the capture
   exit nonzero. The raw worker and gate output stays in `<work>/capture` on
   the builder and is not in the archive. The rest of the work directory
   stays; delete old ones by hand.

Each run uses a new work directory and its own model mapping, and a run that
reaches cleanup leaves nothing that blocks the next. A run that ends without
cleanup (a killed client, a cancelled workflow) leaves its pair container
(a fixed name, `kernel-cache-pair`) and its mapping; the next capture's
**start** refuses until `guest/capture.sh <that work directory> cleanup` runs
on the builder.

The output directory gets `manifest.json`, `seed.tar` (the files the manifest
lists), `fingerprint.json`, `layout.json` (the plan), `gpus.csv`,
`summary.json` (revision, fingerprint, manifest SHA-256, file count and bytes,
SHA-256 of the plan, of the pair spec run and of the manifest script, GPUs and
driver, phase times, the model the gate pins) and `logs.tar.gz`. A run
skipped because the seed is published writes only `manifest.json` (the
published one) and `summary.json` (`skipped`, the URL and the manifest's
SHA-256); its artifact holds no `seed.tar`, so a verify of that run stops.

## Inputs

- `--engine-image`: `ghcr.io/confidential-dot-ai/confidential-sglang/engine@sha256:<digest>`.
- `--plan`: the launch plan, `/opt/sglang/layouts/<plan>.json` in the image.
- `--pair-spec`: the rendered `sglang-pair` container of this image and plan
  (`image`, `command`, `args`, `env`), for example from `helm template` of the
  confidential-inference chart with the release's values. The tool refuses a
  spec of another image digest or plan. It must hold no secret values: the
  spec is copied to the builder and, in the workflow, is a public input. Its
  command, args and env must be the chart's: `<python>
  /usr/local/bin/sglang-pair`, one `--config-json` and one `--run-dir=<dir
  below /tmp>`, and only `HOME` and `HOSTNAME` as plain values. Each worker's
  env must be exactly its plan worker's (without `CUDA_VISIBLE_DEVICES` and
  `SGLANG_HOST_IP`) plus the two the chart adds (`CHART_ENV`); the chart's
  optional `FLASHINFER_DISABLE_JIT` is a kernel switch no plan sets and is
  refused. The flags the chart sets must appear once each as
  the chart writes them (`--model-path=<the gate's --path>`,
  `--served-model-name=<name>`, `--host=0.0.0.0`,
  `--warmups=confidential_cold_path`). The pair runs as the spec says,
  `parallelStart` included: the seed is what the deployment's own start
  compiles. Each worker must set `SGLANG_CACHE_DIR` below `/tmp` and
  the compiler caches whose default is elsewhere (`CACHE_ENV` in
  `capture.py`) inside it, as the plans do. Inside it too must be the other
  known caches (`OPTIONAL_CACHE_ENV`), any path in a variable whose name looks
  like a cache (`CACHE_NAME`: `CACHE`, `WORKSPACE`, `EXTENSIONS`, `_HOME`,
  `_TMP`) and any path below `/tmp`. A library that writes a cache to a
  default path the env does not name (under `HOME=/tmp`) is caught only by
  the top-level directory check and a completeness check: those lists are
  the policy, kept current as Order and ownership says.

  The spec's numbers must be integers within the supervisor's bounds
  (`statusPort` and worker ports 1024 to 65534, timeouts 1 to 86400 s, worker
  `gpus` 1 to 8 and `ranks` equal to it); the tool checks them before it
  connects, since the builder side uses some of them as root. Each worker's
  role, GPU count and port must be its plan worker's. The model gate must be
  the chart's command for a verity model volume: `wait-for-model` with only
  its documented `--name=value` options (`GATE_OPTIONS`) and the no-op
  `--private-server-output`, then `--` and the
  plan's Engram holder for the gate's `--path`. Render the spec without
  `inference.pair.kernelCache.seed` and `inference.model.download`: the gate
  they wrap is refused.
- `--model-device`, `--verity-salt`, `--verity-data-blocks`
  (`--verity-hash-offset`, default data blocks x 4096): the model volume the
  spec's model gate pins, as a block device on the builder. The root hash is
  the gate's `--expected-verity-root`; the salt, data block count and hash
  offset are the volume's other dm-verity parameters, recorded with the
  volume image when it was built (the `veritysetup format` output that also
  gave the root hash). The device is the volume's disk as attached to the
  builder (`/dev/disk/by-id/...`). **prepare** checks them right after
  **health**: with a wrong value the mount fails or the mapping reports
  corrupt blocks.
- `--manifest-script`: `scripts/kernel-cache-manifest.py` of the
  confidential-inference release that will deploy the seed (the workflow
  takes its commit SHA, `framework_ref`, which must be on
  confidential-inference's `main`). It must include
  confidential-dot-ai/confidential-inference#532: an older script keeps
  run-time state (locks, logs, pid files) in the manifest and so in the seed.
  Before connecting to the builder the tool runs it on a small cache (one
  kernel file, a lock, a log and a pid file) and stops unless it writes the
  expected revision and only the kernel file, so an older script fails here (`--skip-manifest-check` leaves that to the caller, as
  the workflow's capture job does: its check job ran it without secrets).
- `--builder`, `--ssh-key`, `--known-hosts`: the builder.
- `--key engine|fingerprint` (default `engine`) and
  `--seed-url-template` (https only), for example
  `https://<model server>/confidential-ai/kernel-cache/resolve/{revision}/manifest.json`.
- `--verify-seed <seed.tar> --verify-manifest <manifest.json>`: start from
  that seed and record what was still compiled (Goals and acceptance); it
  takes no `--seed-url-template`.

`--dry-run` checks the inputs (and the manifest script when given) and
prints the guest parameters and the spec it would run, without a builder.

## The builder

A plain VM, not a Kubernetes or C8s node: the cache of a pair in a
confidential pod cannot be read from outside, so a seed is always captured
outside it. The deployment gets exactly the bytes the builder wrote (the
pinned manifest) and so trusts the builder (Who is trusted).

- The GPUs and GPU model of the plan (4x B300 for the `dsv41-b300-4x-*` plans).
- Docker with the NVIDIA CDI spec (`nvidia.com/gpu=all`), `dmsetup`
  (`--dmsetup` for another path), `curl`, `python3`, `tar`.
- The model volume attached as a block device, and about 50 GiB free for the
  engine image and the work directory
  (`/var/lib/kernel-cache-capture/<first 12 hex of the digest>-<plan>-<UTC time>`, or a new
  `--work`).
- SSH as root, or as a user with passwordless `sudo`.
- On builders whose Docker bridge MTU (1500, or 1420 on some images) is above
  the NIC's (1320 on some cloud GPU VMs), large downloads from inside a bridge
  container stall. The capture downloads nothing inside containers (dockerd
  pulls the image on the host network), so it is not affected; a change that
  adds such a download needs host networking or a network created with
  `com.docker.network.driver.mtu` set to the NIC's MTU.

The builder is a trust boundary for the model and for the seed. Its root
can read the model weights (the volume is dm-verity, not encrypted) and
everything the pair does, and writes the seed. The pair's network is internal
(no route out, no published port), so no other host reaches its workers;
the builder itself should still accept nothing but SSH from outside. Use a
builder owned by the operators who deploy the model, with root SSH only for
them and the `kernel-cache-builder` environment, and only for models whose
weights may be on such a host outside a confidential VM. If a model's weights
must not leave the confidential deployment, do not capture its seed with
this tool. No user data reaches the builder: the only request is the fixed
smoke chat.

## Run it

From a machine that reaches the builder:

```sh
tools/kernel-cache-capture/capture.py \
  --engine-image ghcr.io/confidential-dot-ai/confidential-sglang/engine@sha256:<digest> \
  --plan dsv41-b300-4x-ced-1214 --pair-spec pair-container.json \
  --model-device /dev/<disk> --verity-salt <salt> --verity-data-blocks <n> \
  --manifest-script ../confidential-inference/scripts/kernel-cache-manifest.py \
  --builder root@<builder> --ssh-key <key> --known-hosts <known_hosts> --out out/
```

Or run the **kernel-cache-seed** workflow (Actions, Run workflow) with the same
inputs (it takes only engine images of this repository); the pair spec goes in as `gzip -c pair-container.json | base64 -w0`.
The workflow runs only from `main`, one capture at a time. Its first job has
no secrets: `framework-script.sh` checks that `framework_ref` is a commit on
confidential-inference's `main` and takes the manifest script from it with
git, then `capture.py --dry-run` checks the inputs it can check without the
builder and the image (the plan and GPU checks run on the builder) and runs
the script's check. The capture job, with the builder's secrets, takes the script again
the same way and runs no framework code on the runner. It has a 3-hour ready
timeout within the 6-hour job limit and uploads the output directory
(`manifest.json`, `seed.tar`, `summary.json`, `fingerprint.json`,
`layout.json`, `gpus.csv`, `logs.tar.gz`) as the artifact
`kernel-cache-seed`. Its inputs, summary and artifact are public with this
repository. `verify_run_id` (an earlier run's id) with `verify_manifest_sha256` (the
SHA-256 of that run's `manifest.json`, the one to pin) verifies that run's
artifact instead of capturing anew; the run must be a successful run of this
workflow on `main`, and its manifest must have that SHA-256, both checked
before the builder is used. `no_worker_logs` is `--no-worker-logs`.

The workflow needs the protected environment `kernel-cache-builder`, limited
to the `main` branch with a required reviewer (its secrets reach the builder
as root), with these secrets:

| Secret | What |
| --- | --- |
| `BUILDER_SSH_TARGET` | `user@host` of the builder, reachable from GitHub-hosted runners |
| `BUILDER_SSH_KEY` | the private key of that user |
| `BUILDER_KNOWN_HOSTS` | the builder's host key line(s); update it when the builder's host key changes |

## Publish

Serve `seed.tar` unpacked with `manifest.json` at the root and each file at
`confidential-ai/kernel-cache/resolve/<revision>/<path>` on the model server of
the deployment, and set the same manifest in
`inference.pair.kernelCache.seed.manifest`. That pinned manifest (its SHA-256
is `manifest_sha256` in `summary.json`) is the trust anchor: the deployment
checks every file against it. The model server should also check every file
against the manifest before serving it.
