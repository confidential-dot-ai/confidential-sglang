# Changelog

Versioned releases of the confidential-sglang engine and router images. Every
main commit that changes an image input still gets its build record
(`images-<12 hex>`); a version names one of those records once it is ready for
downstream use (confidential-inference recipes).

To release: open a PR that sets `confidential/VERSION` to the new version and
moves the `[Unreleased]` entries into a `## [X.Y.Z] - YYYY-MM-DD` section.
After it merges and the images run for that commit succeeds, the release
workflow tags both images `vX.Y.Z` (same digests, no rebuild) and creates the
GitHub release `release-vX.Y.Z` with this section and the image references.
Git tags are `release-v*`, not `v*`: upstream SGLang derives its package
version from `v*` tags.

Pre-1.0: a minor version may change launcher flags, plan names or env files a
recipe uses; a patch version does not.

## [Unreleased]

## [0.1.0] - 2026-12-02

First versioned release. SGLang upstream 314bce7 plus this fork's DeepSeek-V4.1
line.

### Added
- DeepSeek-V4.1-Flash 1M plans: `dsv41-1m-ced` (4x B200, PP2 prefill) and the
  4x B300 plans, with CED and 429 admission on.
- PD prefill admission: a request that cannot reach its first token by its
  deadline gets 429 with Retry-After instead of queueing (#43, #47, #50).
  With `SGLANG_PREFILL_ADMIT_COST_CURVE` set, queued work is priced by prompt
  size.
- Launcher boot warmup retries a 429 (#45).

### Fixed
- A lost KV handoff in the 1M plans ends the request after 3 min, not 20 (#48).
- PD prefill no longer stacks same-size long prompts on one GPU, and a request
  prefill drops after decode registered it now fails on decode instead of
  hanging until the client times out (#51).
