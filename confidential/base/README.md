# Prebuilt base images

The engine and router images share two heavy, rarely-changing pieces that are
built once and pinned by immutable digest in git, like the CUDA/Python/Rust base
images: the router wheel (`router-wheel.Dockerfile`) and the engine base
(`engine-base.Dockerfile`). The images workflow's `base` and `engine-base` jobs
resolve each pin, reuse the image when it is present, and on a miss build it
twice and verify it reproduces to the pin.

## The pins

`router-wheel.digest` and `engine-base.digest` are each three lines:

```
ghcr.io/confidential-dot-ai/confidential-sglang/<image>@sha256:<64 hex>   # the image, by digest
<64 hex>                                                                  # content hash of the inputs
<integer>                                                                 # SOURCE_DATE_EPOCH
```

The content hash is a commit-graph-independent digest of the input files
(`image_inputs.py inputs-hash`, a SHA-256 over the git object ids of the paths in
`<image>-inputs.txt`). The `base` job fails unless the inputs still hash to the
pinned value, so a change to any input that is not matched by a pin bump stops
CI. Because the hash and the epoch do not depend on the commit graph, the pin
validates identically on a PR branch and after the PR merges to main (where the
first-parent input commit is the merge commit).

## Updating a pin

Any PR that changes a wheel input (the paths in `router-wheel-inputs.txt`:
`router-wheel.Dockerfile`, its dockerignore, `router-wheel-inputs.txt`,
`confidential/router/canonicalize_wheel.py`, `sgl-model-gateway/`) or an engine
base input (`engine-base-inputs.txt`) must update the matching `.digest` in the
same PR. CI will fail with the exact value to record.

To get the values for a wheel bump (the images workflow does this for you on a
`publish=false` run; the error names the digest):

1. Build the image twice on CI from the input commit with a chosen
   `SOURCE_DATE_EPOCH`, confirm the two digests match.
2. Record line 1 `<image>@sha256:<that digest>`, line 2 the content hash
   (`image_inputs.py inputs-hash --inputs <image>-inputs.txt <commit>`), line 3
   the `SOURCE_DATE_EPOCH` you built with.

A `publish=false` run with a stale pin rebuilds the image, verifies it is
reproducible, and reports the digest to record; it never pushes to ghcr. A
publishing (main) run builds it twice and pushes it by digest.
