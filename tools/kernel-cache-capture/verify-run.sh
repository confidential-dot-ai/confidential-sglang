#!/usr/bin/env bash
# The kernel-cache-seed workflow's verify inputs (README.md, Run it):
#   verify-run.sh run       VERIFY_RUN_ID is a successful run of this workflow on main of this repository
#   verify-run.sh manifest  <dir>/manifest.json of that run's artifact has SHA-256 VERIFY_MANIFEST_SHA256
set -euo pipefail
[[ $VERIFY_RUN_ID =~ ^[0-9]+$ ]] || { echo "verify_run_id is not a run id: $VERIFY_RUN_ID" >&2; exit 1; }
[[ $VERIFY_MANIFEST_SHA256 =~ ^[0-9a-f]{64}$ ]] || { echo "verify_manifest_sha256 is not 64 hex" >&2; exit 1; }
case $1 in
run)
  found=$(gh api "repos/$GITHUB_REPOSITORY/actions/runs/$VERIFY_RUN_ID" \
    --jq '[.path, .head_branch, .event, .conclusion, .repository.full_name, .head_repository.full_name] | join(" ")')
  expected=".github/workflows/kernel-cache-seed.yml main workflow_dispatch success $GITHUB_REPOSITORY $GITHUB_REPOSITORY"
  [ "$found" = "$expected" ] || { echo "run $VERIFY_RUN_ID is not a successful kernel-cache-seed run on main: $found" >&2; exit 1; }
  ;;
manifest)
  echo "$VERIFY_MANIFEST_SHA256  $2/manifest.json" | sha256sum -c --quiet
  ;;
*)
  echo "usage: verify-run.sh run|manifest <dir>" >&2; exit 2
  ;;
esac
