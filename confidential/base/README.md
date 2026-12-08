# Prebuilt base images

The engine and router images share one heavy, rarely-changing piece that is
built once and pinned by immutable digest in git, like the CUDA/Python/Rust base
images: the router wheel (`router-wheel.Dockerfile`). The images workflow's
`base` job resolves the pin, reuses the image when it is present, and on a miss
builds it twice and verifies it reproduces to the pin.

(The engine base is a separate, planned extraction that is not part of this
repository yet.)

## The pin

`router-wheel.digest` is three lines:

```
ghcr.io/confidential-dot-ai/confidential-sglang/router-wheel@sha256:<64 hex>   # the image, by digest
<64 hex>                                                                       # content hash of the inputs
<integer>                                                                      # SOURCE_DATE_EPOCH
```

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
other is a miss, not a stale-wheel hit.

## Updating a pin

Any PR that changes a wheel input (the paths in `router-wheel-inputs.txt`:
`router-wheel.Dockerfile`, its dockerignore, `router-wheel-inputs.txt`,
`confidential/router/canonicalize_wheel.py`, `sgl-model-gateway/`) must update
`router-wheel.digest` in the same PR. CI will fail with the exact value to
record.

To bump the pin:

1. Update line 2 to the new content hash
   (`image_inputs.py inputs-hash --inputs router-wheel-inputs.txt <input commit>`).
   This is what actually changed.
2. Run the images workflow with `publish=false`. The new content-hash tag does
   not exist yet, so the `base` job treats the pin as a miss, builds the wheel
   twice from the input commit with line 3's `SOURCE_DATE_EPOCH`, confirms the
   two builds match, and fails at the compare step naming the built digest to
   record. It never pushes to ghcr.
3. Record that digest on line 1 (`router-wheel@sha256:<that digest>`) and leave
   line 3 (`SOURCE_DATE_EPOCH`) unchanged unless a build genuinely requires a new
   timestamp; if you do change it, re-derive line 1 with the new epoch (the
   digest depends on it). Re-run `publish=false` to confirm the two clean builds
   now match the pin.

A publishing (main) run with a missing wheel builds it twice, checks the pin, and
pushes it by digest with the content-hash tag.
