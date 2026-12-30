#!/usr/bin/env bash
# Write <dir>/kernel-cache-manifest.py from FRAMEWORK_REF, a commit on confidential-inference's
# main, and check ENGINE_IMAGE (an engine image of this repository). Git only: nothing of the
# framework runs here. Used by the kernel-cache-seed workflow before any secret is in reach.
#   ENGINE_IMAGE=... FRAMEWORK_REF=<40 hex> framework-script.sh <dir>
set -euo pipefail
out=$1
[[ "$ENGINE_IMAGE" =~ ^ghcr\.io/confidential-dot-ai/confidential-sglang/engine@sha256:[0-9a-f]{64}$ ]] ||
  { echo "engine_image is not an engine image of this repository" >&2; exit 1; }
[[ "$FRAMEWORK_REF" =~ ^[0-9a-f]{40}$ ]] || { echo "framework_ref is not a commit SHA" >&2; exit 1; }
mkdir -p "$out"
repo=$(mktemp -d)
git clone -q --filter=blob:none --no-checkout --single-branch --branch main \
  https://github.com/confidential-dot-ai/confidential-inference.git "$repo"
git -C "$repo" merge-base --is-ancestor "$FRAMEWORK_REF" origin/main ||
  { echo "framework_ref $FRAMEWORK_REF is not a commit on confidential-inference main" >&2; exit 1; }
git -C "$repo" show "$FRAMEWORK_REF:scripts/kernel-cache-manifest.py" > "$out/kernel-cache-manifest.py"
rm -rf "$repo"
