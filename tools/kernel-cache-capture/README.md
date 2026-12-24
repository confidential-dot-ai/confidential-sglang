# Kernel cache capture

A pair compiles its kernels (Triton, Inductor, FlashInfer, DeepGEMM, CUDA
graphs) into the plan's kernel cache directory on every cold start: about
1.5 hours with all workers starting together on 4x B300, longer one at a time.
A **seed** is a warm copy of that directory. A deployment fetches it before the
model gate, checks every file against a pinned manifest, and skips most of the
compile (confidential-inference chart, `inference.pair.kernelCache.seed`).

A seed belongs to one set of kernel inputs and one launch plan. Its revision
is `sha256-<kernel fingerprint>-<plan>` (below), so the seed of a new engine
image can be made when the image is released, before any deployment needs it,
and an image that changes no kernel reuses the seed of the one before. This
tool does that on a GPU builder, with one command or one workflow run.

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
  left out.

A change to anything else (the pair supervisor, the model gate, fetch-model,
grammar or HTTP code) keeps the fingerprint, so the seed is reused. Diff the
`inputs` of two images to see why their fingerprints differ. A capture fails
when the seed has a top-level cache directory that `CACHE_DIRS` does not name,
so a new cache gets its packages listed before a seed relies on it.

`--key engine` keys the seed by the engine image digest instead,
`sha256-<engine image digest>-<plan>`, as seeds were keyed before.

### Migration

The seed's trust does not change: a deployment trusts the seed through the
SHA-256 of its manifest, pinned in the pair's arguments and so in its
allowlist entry, not through its revision. A revision only names where the
files are served.

- Seeds keyed by an engine digest keep working; nothing re-keys them.
- The revision has the same form, `sha256-<64 hex>-<plan>`, so a server that
  serves `<repository>/resolve/<revision>/<path>` serves both.
- The confidential-inference chart today refuses a seed whose revision is not
  `sha256-<engine image digest>-<plan>`. Deploying a fingerprint-keyed seed
  needs the chart to take the fingerprint (or the revision) as a value next to
  the manifest; until then, capture with `--key engine`.
- `scripts/kernel-cache-manifest.py` derives the revision from the digest of
  `--engine-image`; the capture passes `kernel-cache@sha256:<fingerprint>` so
  that it writes the fingerprint revision unchanged.

### Is a seed stale?

After a seeded start, the workers should compile and autotune almost nothing:
the `jit_compile` events after `worker_ready` and the autotuner's log lines
should be about 0 (a validated seeded 4x B300 start logged 0 autotuner lines,
against 154 cold). More than that means the seed does not cover this image:
capture a new one, and add the input that changed to the fingerprint.

### Risks

- Autotune results (FlashInfer, DeepGEMM, Triton autotune) are reused for any
  image with the same fingerprint. If a kernel's implementation changed without
  a change to a fingerprint input, the reused tuning can be slower than a fresh
  one (not wrong: compiled code is keyed by its own source in each cache, so a
  changed kernel is compiled again). That is why the tuning libraries'
  versions and the kernel sources are inputs.
- A kernel source outside the sglang package and outside the listed packages
  is not an input. The staleness check above catches it.

## What it does

`capture.py` copies `guest/` to the builder over SSH and runs these phases
(`guest/capture.sh <work> <phase>`), each as root. After **fingerprint**, a
seed whose URL (`--seed-url-template` with `{revision}`) answers 200 is not
captured again.

1. **health**: `nvidia-smi` answers within 60 s, Docker answers, the NVIDIA CDI
   spec exists, the model device exists. A driver that hangs at boot fails
   here; restart the builder and run again.
2. **fingerprint**: pull the engine image by digest and compute its kernel
   fingerprint, which names the seed.
3. **prepare**: map the model volume as a
   read-only dm-verity device with the root hash that the pair's model gate
   pins, and mount its EROFS read-only. There is no full-disk verity scan:
   the mapping checks every block read against the pinned root, and a bad
   block is an I/O error that fails the load.
4. **start**: run the pair of the spec in the engine image, as the chart does:
   uid 1001, all capabilities dropped, no new privileges, private IPC and PID,
   64 GiB `/dev/shm`, all GPUs through CDI, a fresh `/tmp`, the model at the
   gate's path, `/sys/dev/block` and `/sys/devices/virtual/block` read-only so
   the unmodified gate sees the mapping. `guest/run_pair.py` runs the image's
   own `sglang-pair` and only sends worker and gate output to log files.
5. **status** (polled): ready when the supervisor's `/readyz` answers 200.
6. **smoke**: one chat through the image's PD router on 127.0.0.1.
7. **stop**: stop the pair; it must exit 0.
8. **snapshot**: `guest/snapshot.py` copies the cache: it leaves out the
   top-level `nv/` (the CUDA cache, the only one the NVIDIA driver keys),
   replaces every symbolic link with its target's bytes, and keeps empty files
   (commit markers). Then the framework's `scripts/kernel-cache-manifest.py`
   writes `manifest.json`, both in the engine image with no network.
9. **logs**, **cleanup**: archive the logs, unmount, remove the mapping. The
   work directory stays on the builder.

The output directory gets `manifest.json`, `seed.tar` (the files the manifest
lists), `fingerprint.json`, `summary.json` (revision, fingerprint, manifest SHA-256, file count and bytes, layout
SHA-256, GPUs and driver, phase times, the spec changes) and `logs.tar.gz`.

## Inputs

- `--engine-image`: `ghcr.io/confidential-dot-ai/confidential-sglang/engine@sha256:<digest>`.
- `--plan`: the launch plan, `/opt/sglang/layouts/<plan>.json` in the image.
- `--pair-spec`: the rendered `sglang-pair` container of a deployment of this
  image and plan (`image`, `command`, `args`, `env` with resolved values), for
  example from `helm template` of the confidential-inference chart. The tool
  refuses a spec of another image digest. It changes only `parallelStart`
  (`--parallel-start true`, the default, as the seed does not depend on it);
  the change is recorded in `summary.json`.
- `--model-device`, `--verity-salt`, `--verity-data-blocks`
  (`--verity-hash-offset`, default data blocks x 4096): the model volume the
  spec's model gate pins, as a block device on the builder. The root hash is
  the gate's `--expected-verity-root`.
- `--manifest-script`: `scripts/kernel-cache-manifest.py` of the
  confidential-inference release that will deploy the seed.
- `--builder`, `--ssh-key`, `--known-hosts`: the builder.
- `--key fingerprint|engine` (default `fingerprint`) and
  `--seed-url-template`, for example
  `https://<model server>/<repository>/resolve/{revision}/<a file every seed has>`.

`--dry-run` checks the inputs and prints the guest parameters and the spec it
would run, without a builder.

## The builder

A plain VM, not a Kubernetes or C8s node: the cache of a pair in a
confidential pod cannot be read from outside, so a seed is always captured
outside it. Its bytes are trusted through the manifest that the deployment
pins, not through where they were built.

- The GPUs and GPU model of the plan (4x B300 for the `dsv41-b300-4x-*` plans).
- Docker with the NVIDIA CDI spec (`nvidia.com/gpu=all`), `dmsetup`
  (`--dmsetup` for another path), `curl`, `python3`, `tar`.
- The model volume attached as a block device, and about 50 GiB free for the
  engine image and the work directory (`/var/lib/kernel-cache-capture/<revision>`,
  or `--work`).
- SSH as root, or as a user with passwordless `sudo`.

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
inputs; the pair spec goes in as `gzip -c pair-container.json | base64 -w0`.
The workflow runs one capture at a time and uploads the output as the artifact
`kernel-cache-seed`.

The workflow needs the protected environment `kernel-cache-builder` with
these secrets:

| Secret | What |
| --- | --- |
| `BUILDER_SSH_TARGET` | `user@host` of the builder, reachable from GitHub-hosted runners |
| `BUILDER_SSH_KEY` | the private key of that user |
| `BUILDER_KNOWN_HOSTS` | the builder's host key line(s); update it when the builder's host key changes |

## Publish

Serve `seed.tar` unpacked with `manifest.json` at the root and each file at
`confidential-ai/kernel-cache/resolve/<revision>/<path>` on the model server of
the deployment, and set the same manifest in
`inference.pair.kernelCache.seed.manifest`. The model server should check every
file against the manifest before serving it.
