# Prebuilt base images

The engine and router images share one heavy, rarely-changing piece that is
built once and pinned by immutable digest in git, like the CUDA/Python/Rust base
images: the router wheel (`router-wheel.Dockerfile`). The images workflow's
`base` job resolves the pin, reuses the image when it is present, and on a miss
builds it twice and verifies it reproduces to the pin.

(The engine base is a separate, planned extraction that is not part of this
repository yet.)

## The pin

`router-wheel.digest` is three bare lines, no trailing comments (the workflow
parses each with `sed -n Np | tr -d '[:space:]'`, so any trailing text becomes
part of the value and fails validation):

```
ghcr.io/confidential-dot-ai/confidential-sglang/router-wheel@sha256:<64 hex>
<64 hex>
<integer>
```

Line 1 is the wheel image by digest, line 2 the content hash of the inputs, and
line 3 the `SOURCE_DATE_EPOCH`.

Line 1's repository must be exactly `${REGISTRY_PREFIX}/router-wheel` from `.github/workflows/images.yml`; the `base` job rejects a mismatched prefix with the `router-wheel.digest line 1 is not <image>@sha256:<64 hex>` error, so a registry rename means editing both the workflow's `REGISTRY_PREFIX` and the pin.

The content hash is a commit-graph-independent digest of the input files
(`image_inputs.py inputs-hash`, a SHA-256 over the git object ids of the paths in
`router-wheel-inputs.txt`). The `base` job fails unless the inputs still hash to
the pinned value, so a change to any input that is not matched by a pin bump
stops CI. Because the hash and the epoch do not depend on the commit graph, the
pin validates identically on a PR branch and after the PR merges to main (where
the first-parent input commit is the merge commit).

The published wheel is tagged `sha-<first 12 of the content hash>` as well as
pushed by digest, so the `base` job treats the wheel as present only when the
pinned digest (line 1) and that content-hash tag (line 2) both resolve and the
tag resolves to the pinned digest. A bump that updates one line but not the
other is a miss, not a stale-wheel hit. A lookup error whose message matches
`MANIFEST_UNKNOWN`, `NAME_UNKNOWN`, `not found`, or `404` is treated as a miss;
any other registry or auth error fails the run rather than falling back to a
rebuild.

## Where the wheel comes from

Only a publishing run on main pushes the wheel to ghcr (by digest, with the
content-hash tag). A `publish=false` run never pushes: on a miss it builds the
wheel, verifies it, and hands it to that run's engine and router build jobs as a
run-scoped OCI-layout artifact, so the images still build from the exact pinned
wheel and ghcr is left unchanged.

## Updating a pin

Any PR that changes a wheel input (the paths in
`confidential/base/router-wheel-inputs.txt`: `router-wheel.Dockerfile`, its
dockerignore, `router-wheel-inputs.txt`,
`confidential/router/canonicalize_wheel.py`, `sgl-model-gateway/`) must update
`router-wheel.digest` in the same PR. CI will fail with the exact value to
record.

To bump the pin:

1. Update line 2 to the new content hash
   (`confidential/ci/image_inputs.py inputs-hash --inputs
   confidential/base/router-wheel-inputs.txt <input commit>`; pass `HEAD`
   locally). This is what actually changed.
2. Trigger the images workflow by hand (`workflow_dispatch` of
   `.github/workflows/images.yml` on the PR branch with the `publish` input set
   to `false`). The new content-hash tag does not exist yet, so the `base` job
   treats the pin as a miss, builds the wheel twice from the input commit with
   line 3's `SOURCE_DATE_EPOCH`, and confirms the two builds match. If the change
   altered the wheel bytes it then fails at the compare step naming the built
   digest to record; if the change left the wheel byte-identical (e.g. a
   comment-only edit) the built digest already equals line 1, so the step passes
   and line 1 stays as is. It never pushes to ghcr.
3. Record that digest on line 1 (`router-wheel@sha256:<that digest>`) and leave
   line 3 (`SOURCE_DATE_EPOCH`) unchanged unless a build genuinely requires a new
   timestamp; if you do change it, re-derive line 1 with the new epoch (the
   digest depends on it). Re-run `publish=false`: line 1 and the content-hash tag
   are still absent from ghcr, so it is again a miss and both clean builds run
   and confirm against line 1 before you merge.

A `publish=false` bump run does more than the `base` job: because `confidential/base` is covered by `confidential/ci/image-inputs.txt`, changing a wheel input also moves the engine and router input commit, so the engine and router build pairs run too (without pushing) and prove both images still build byte-identical against the bumped wheel.

To avoid two ~25-minute CI wheel compiles, you can learn line 1 locally instead of from the step-2 failure: build the wheel once with "Building the engine/router images locally against an unpublished wheel" below (same pinned `SOURCE_DATE_EPOCH` and reproducible output settings), read its digest, record it on line 1, then run a single `publish=false` dispatch for the two-build CI verification.

A publishing (main) run with a missing wheel builds it twice, checks the pin, and
pushes it by digest with the content-hash tag.


## Building the engine/router images locally against an unpublished wheel

The engine and router Dockerfiles take `--build-arg ROUTER_WHEEL=$(head -n1 confidential/base/router-wheel.digest)`. That ref resolves from ghcr only after a publishing main run has pushed the wheel, so the one-liner works only on a hit. On a PR branch that bumps a wheel input, the wheel is not in ghcr yet; build it locally first, with line 3's pinned epoch (the wheel Dockerfile requires `SOURCE_DATE_EPOCH`, and the digest depends on it), into an OCI layout directory, then feed that to the image build.

Build the wheel to an OCI layout: `docker buildx build -f confidential/base/router-wheel.Dockerfile --build-arg SOURCE_DATE_EPOCH=$(sed -n 3p confidential/base/router-wheel.digest) --output type=oci,tar=false,dest=/tmp/wheel-oci,rewrite-timestamp=true --provenance=false --sbom=false .` and read its digest: `digest=$(jq -r '.manifests[0].digest' /tmp/wheel-oci/index.json)`.

Then run the engine/router `docker buildx build` command from the Dockerfile header (`confidential/engine/Dockerfile` / `confidential/router/Dockerfile`), but replace its `--build-arg ROUTER_WHEEL=$(head -n1 ...)` line with the two flags below (keep the header's `--build-arg SOURCE_REVISION=...` and `--build-arg SOURCE_DATE_EPOCH=...`, which both Dockerfiles require), e.g. for the engine:

```
docker buildx build -f confidential/engine/Dockerfile \
  --build-arg SOURCE_REVISION=$(git rev-parse HEAD) \
  --build-arg SOURCE_DATE_EPOCH=$(git show -s --format=%ct HEAD) \
  --build-arg ROUTER_WHEEL=router-wheel-pinned \
  --build-context router-wheel-pinned=oci-layout:///tmp/wheel-oci@$digest \
  --output type=oci,dest=engine.tar,rewrite-timestamp=true --provenance=false .
```

`ROUTER_WHEEL` is the context name here, not an image ref; the Dockerfile's `FROM ${ROUTER_WHEEL}` resolves to the OCI layout by digest. (Alternatively, load the wheel into the local registry/daemon as a tagged image and pass `--build-arg ROUTER_WHEEL=<image>@$digest`.)

## What exercises the run-scoped artifact handoff

The `publish=false` miss path (a `workflow_dispatch` of `.github/workflows/images.yml` on the branch with `publish` false, when the wheel is not in ghcr) is what exercises the OCI-layout handoff: the `base` job uploads the wheel as the `router-wheel-oci` artifact and sets `build_context=router-wheel-pinned=oci-layout://.../wheel-oci@<digest>`, and the engine and router build jobs resolve `FROM ${ROUTER_WHEEL}` (= `router-wheel-pinned`) from it. A green run builds each image twice and the compare steps report byte-identical digests. Re-run that dispatch on a pin bump to confirm the handoff before merging.
