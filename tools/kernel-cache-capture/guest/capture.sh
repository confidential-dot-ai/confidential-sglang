#!/usr/bin/env bash
# Guest side of tools/kernel-cache-capture/capture.py: one phase per call, as root on the builder.
#   capture.sh <work directory> health|fingerprint|prepare|start|status|smoke|stop|snapshot|logs|cleanup
# <work>/kit holds this script, params.env (written by capture.py), the pair spec and the helpers.
set -euo pipefail
W=$1
phase=$2
K=$W/kit
# shellcheck source=/dev/null
. "$K/params.env"
# capture.py checks these; numbers only, because bash arithmetic and URLs below take them as root.
for name in STATUS_PORT STOP_SECONDS VERITY_DATA_BLOCKS VERITY_HASH_OFFSET PAIR_UID WORKER_LOGS VERIFY_SEED; do
  [[ ${!name} =~ ^[0-9]+$ ]] || { echo "capture: $name is not a number" >&2; exit 1; }
done
PAIR=kernel-cache-pair
ROUTER=kernel-cache-router
# The model mapping of this work directory only (the model gate needs the c8s-verity- prefix).
WORK_ID=$(printf '%s' "$W" | sha256sum | cut -c1-12)
MAPPER=c8s-verity-capture-$WORK_ID
# The pair's network: internal (no route out, nothing published), like a pod's own network namespace.
# Its workers bind 0.0.0.0 as the chart says, reachable only from this host.
NET=kernel-cache-$WORK_ID
mkdir -p "$W/logs"
log() { printf '%s %s %s\n' "$(date -u +%FT%TZ)" "$phase" "$*" | tee -a "$W/logs/phases.log" >&2; }
die() { log "error: $*"; exit 1; }
in_engine() { # run a command in the engine image without network or GPU
  docker run --rm --network none --user 0:0 --entrypoint "$PAIR_PYTHON" "$@"
}
# Containers of this work directory carry its path, so cleanup removes only its own.
LABEL=kernel-cache-capture.work
ours() { [ "$(docker inspect -f "{{index .Config.Labels \"$LABEL\"}}" "$1" 2>/dev/null)" = "$W" ]; }
exists() { docker inspect "$1" >/dev/null 2>&1; }
pair_ip() { docker inspect -f "{{(index .NetworkSettings.Networks \"$NET\").IPAddress}}" "$PAIR"; }

case $phase in
health)
  # A wedged driver hangs nvidia-smi and keeps docker from starting: restart the builder then.
  gpus=$(timeout -k 5 60 nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)
  [ "${gpus:-0}" -gt 0 ] || die "nvidia-smi lists no GPU within 60 s (driver not ready; restart the builder)"
  timeout -k 5 60 docker info >/dev/null 2>&1 || die "docker does not answer within 60 s"
  [ -e /var/run/cdi/nvidia.yaml ] || [ -e /etc/cdi/nvidia.yaml ] || die "no NVIDIA CDI spec"
  [ -b "$MODEL_DEVICE" ] || die "$MODEL_DEVICE is not a block device"
  timeout -k 5 60 nvidia-smi --query-gpu=name,driver_version --format=csv,noheader > "$W/logs/gpus.csv"
  log "ok: $gpus GPUs, $(head -1 "$W/logs/gpus.csv")"
  ;;
fingerprint)
  log "pull $ENGINE"
  docker pull -q "$ENGINE" >/dev/null
  in_engine "$ENGINE" -c 'import sys; sys.stdout.write(open(sys.argv[1]).read())' "/opt/sglang/layouts/$PLAN.json" \
    > "$W/layout.json" || die "the engine image has no plan $PLAN (/opt/sglang/layouts/$PLAN.json)"
  in_engine --mount "type=bind,src=$K,dst=/kit,readonly" "$ENGINE" /kit/fingerprint.py \
    --layout "/opt/sglang/layouts/$PLAN.json" > "$W/fingerprint.json"
  log "kernel fingerprint $(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["fingerprint"])' "$W/fingerprint.json")"
  ;;
prepare)
  # The model gate accepts only a c8s dm-verity mapping of the pinned root. Every read through the
  # mapping is checked against that root, so no full-disk scan is needed.
  ! "$DMSETUP" info "$MAPPER" >/dev/null 2>&1 || die "$MAPPER exists: this work directory was prepared before"
  mm=$(lsblk -dno MAJ:MIN "$MODEL_DEVICE" | tr -d ' ')
  "$DMSETUP" --noudevsync create "$MAPPER" --readonly --uuid "C8S-VERITY-$VERITY_ROOT-capture-$WORK_ID" --table \
    "0 $((VERITY_DATA_BLOCKS * 8)) verity 1 $mm $mm 4096 4096 $VERITY_DATA_BLOCKS $((VERITY_HASH_OFFSET / 4096)) sha256 $VERITY_ROOT $VERITY_SALT"
  "$DMSETUP" --noudevsync mknodes
  "$DMSETUP" table "$MAPPER" | grep -q " $VERITY_ROOT $VERITY_SALT\$" || die "$MAPPER is not a mapping of the pinned root"
  mkdir -p "$W/model"
  # Wrong verity parameters (device, salt, data blocks, hash offset) fail the mount's first reads.
  mountpoint -q "$W/model" || mount -t erofs -o ro "/dev/mapper/$MAPPER" "$W/model" ||
    die "the model volume does not mount through the mapping: check --model-device and the verity parameters"
  ls -R "$W/model" >/dev/null
  "$DMSETUP" status "$MAPPER" | grep -q ' V$' || die "$MAPPER reports corrupted blocks: wrong verity parameters"
  log "model mounted at $W/model"
  ;;
start)
  [ ! -e "$W/runtime-tmp" ] || die "$W/runtime-tmp exists: use a new work directory for a clean capture"
  mkdir -p "$W/runtime-tmp" "$W/capture"
  chown "$PAIR_UID:$PAIR_UID" "$W/runtime-tmp" "$W/capture"
  ! exists "$PAIR" || die "container $PAIR exists: another capture runs, or one was not cleaned up"
  logs=()
  [ "$WORKER_LOGS" = 1 ] || logs=(--no-worker-logs)
  if [ "$VERIFY_SEED" = 1 ]; then
    # Start from the seed of an earlier capture, as a seeded deployment does (as the pair's uid).
    in_engine --mount "type=bind,src=$W/runtime-tmp,dst=/tmp" --mount "type=bind,src=$K,dst=/kit,readonly" \
      "$ENGINE" /kit/snapshot.py --cache "$CACHE_DIR" --fill /kit/verify-seed.tar > "$W/seeded.json"
    chown -R "$PAIR_UID:$PAIR_UID" "$W/runtime-tmp"
    log "seeded $(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$W/seeded.json") files"
  fi
  docker network inspect "$NET" >/dev/null 2>&1 || docker network create --internal --label "$LABEL=$W" "$NET" >/dev/null
  docker run -d --name "$PAIR" --label "$LABEL=$W" --user "$PAIR_UID:$PAIR_UID" --hostname "$PAIR_HOSTNAME" \
    --cap-drop ALL --security-opt no-new-privileges --ipc private --shm-size 64g \
    --device nvidia.com/gpu=all --network "$NET" --stop-timeout "$STOP_SECONDS" \
    --mount "type=bind,src=$W/model,dst=$MODEL_PATH,readonly" \
    --mount type=bind,src=/sys/dev/block,dst=/sys/dev/block,readonly \
    --mount type=bind,src=/sys/devices/virtual/block,dst=/sys/devices/virtual/block,readonly \
    --mount "type=bind,src=$W/runtime-tmp,dst=/tmp" \
    --mount "type=bind,src=$W/capture,dst=/capture" \
    --mount "type=bind,src=$K,dst=/kit,readonly" \
    --entrypoint "$PAIR_PYTHON" "$ENGINE" /kit/run_pair.py --spec /kit/pair-container.json --logs /capture "${logs[@]}" >/dev/null
  log "pair started"
  ;;
status)
  state=$(docker inspect -f '{{.State.Status}} {{.State.ExitCode}}' "$PAIR" 2>/dev/null || echo missing)
  case $state in
  running*)
    code=$(curl -s -m 15 --connect-timeout 5 -o /dev/null -w '%{http_code}' "http://$(pair_ip):$STATUS_PORT/readyz" || true)
    if [ "$code" = 200 ]; then echo ready; else echo "starting (readyz $code)"; fi
    ;;
  *) echo "pair $state" ;;
  esac
  ;;
smoke)
  ! exists "$ROUTER" || die "container $ROUTER exists: another capture runs, or one was not cleaned up"
  # URLs and ports only (capture.py smoke_router), so words split on spaces.
  read -r -a router_args <<< "$SMOKE_ROUTER_ARGS"
  # In the pair's network namespace: the workers on 127.0.0.1, the router on the pair's address.
  docker run -d --name "$ROUTER" --label "$LABEL=$W" --network "container:$PAIR" --user "$PAIR_UID:$PAIR_UID" --cap-drop ALL \
    --security-opt no-new-privileges --entrypoint "$PAIR_PYTHON" "$ENGINE" -m sglang_router.launch_router \
    --pd-disaggregation "${router_args[@]}" --host 0.0.0.0 --port 18000 \
    --prometheus-host 127.0.0.1 --prometheus-port 19100 >/dev/null
  body=$(python3 -c 'import json,sys; print(json.dumps({"model": sys.argv[1], "temperature": 0, "max_tokens": 32,
    "messages": [{"role": "user", "content": "Reply with exactly: kernel cache capture"}],
    "chat_template_kwargs": {"thinking": False}}))' "$SMOKE_MODEL")
  # At most 26 minutes (capture.py SMOKE_SECONDS), part of the workflow's time budget.
  for _ in $(seq 12); do
    if curl -sf -m 120 -H 'Content-Type: application/json' -d "$body" \
      "http://$(pair_ip):18000/v1/chat/completions" > "$W/logs/smoke.json"; then
      break
    fi
    sleep 10
  done
  docker logs "$ROUTER" > "$W/logs/smoke-router.log" 2>&1 || true
  docker rm -f "$ROUTER" >/dev/null
  python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["choices"][0]["message"]["content"])' \
    "$W/logs/smoke.json" >&2 || die "no answer from the pair"
  log "smoke answered"
  ;;
stop)
  # capture.py STOP_SECONDS: an idle pair stops in far less; a slower stop fails the capture.
  docker stop -t "$STOP_SECONDS" "$PAIR" >/dev/null
  state=$(docker inspect -f '{{.State.Status}} {{.State.ExitCode}}' "$PAIR")
  log "pair $state"
  [ "$state" = "exited 0" ] || die "the pair did not stop cleanly"
  ;;
snapshot)
  [ ! -e "$W/seed" ] || die "$W/seed exists"
  mkdir "$W/seed"
  in_engine --mount "type=bind,src=$W/runtime-tmp,dst=/tmp,readonly" --mount "type=bind,src=$W/seed,dst=/seed" \
    --mount "type=bind,src=$K,dst=/kit,readonly" "$ENGINE" /kit/snapshot.py --cache "$CACHE_DIR" --out /seed \
    > "$W/logs/snapshot.json"
  in_engine --mount "type=bind,src=$W/seed,dst=/seed,readonly" --mount "type=bind,src=$K,dst=/kit,readonly" \
    "$ENGINE" /kit/kernel-cache-manifest.py /seed --repository confidential-ai/kernel-cache \
    --engine-image "$MANIFEST_IMAGE" --plan "$PLAN" > "$W/manifest.json"
  python3 - "$W" "$REVISION" <<'PY'
import hashlib, importlib.util, json, sys
from pathlib import Path
work, revision = Path(sys.argv[1]), sys.argv[2]
raw = (work / "manifest.json").read_bytes()
manifest = json.loads(raw)
assert manifest["immutable_revision"] == revision, manifest["immutable_revision"]
files = manifest["files"]
def load(name):
    spec = importlib.util.spec_from_file_location(name, work / f"kit/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
fingerprint, snapshot = load("fingerprint"), load("snapshot")
# Only regular files inside the seed tree go into seed.tar, whatever the manifest lists.
try:
    seed_files = snapshot.seed_files(work / "seed", [f["path"] for f in files])
except (snapshot.SnapshotError, OSError) as error:
    sys.exit(f"the manifest does not list the seed's files: {error}")
unmapped = snapshot.unnamed(work / "seed", fingerprint.CACHE_DIRS)
if unmapped:
    sys.exit(f"the seed has top-level entries that are not cache directories fingerprint.py CACHE_DIRS names: {unmapped}")
(work / "seed-files.txt").write_bytes(seed_files)
verify = None
if (work / "seeded.json").exists():
    new = snapshot.new_files(json.loads((work / "seeded.json").read_text()), files)
    verify = {"seeded_files": len(json.loads((work / "seeded.json").read_text())), "new_files": len(new),
              "new_paths": new[:200]}
summary = {
    "revision": revision,
    "fingerprint": json.loads((work / "fingerprint.json").read_text())["fingerprint"],
    "manifest_sha256": hashlib.sha256(raw).hexdigest(),
    "files": len(files),
    "bytes": sum(f["size"] for f in files),
    "empty_files": sum(1 for f in files if f["size"] == 0),
    "layout_sha256": hashlib.sha256((work / "layout.json").read_bytes()).hexdigest(),
    "pair_spec_sha256": hashlib.sha256((work / "kit/pair-container.json").read_bytes()).hexdigest(),
    "manifest_script_sha256": hashlib.sha256((work / "kit/kernel-cache-manifest.py").read_bytes()).hexdigest(),
    "materialized_symlinks": json.loads((work / "logs/snapshot.json").read_text()),
    "gpus": (work / "logs/gpus.csv").read_text().splitlines(),
    "phases": (work / "logs/phases.log").read_text().splitlines(),
    **({"verify": verify} if verify else {}),
}
(work / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
print(revision, summary["files"], summary["bytes"], file=sys.stderr)
PY
  tar -C "$W/seed" --null --verbatim-files-from -T "$W/seed-files.txt" -cf "$W/seed.tar"
  log "seed $(wc -c < "$W/seed.tar") bytes"
  ;;
logs)
  # The supervisor's own records only. The raw worker and gate output stays in $W/capture on
  # the builder: it is not reviewed for what it may print.
  ! ours "$PAIR" || docker logs --timestamps "$PAIR" > "$W/logs/pair.log" 2>&1 || true
  tar -C "$W" -czf "$W/logs.tar.gz" logs
  ;;
cleanup)
  # Every step runs; the phase fails at the end if one did.
  failed=0
  for c in "$ROUTER" "$PAIR"; do ! ours "$c" || docker rm -f "$c" >/dev/null || failed=1; done
  ! docker network inspect "$NET" >/dev/null 2>&1 || docker network rm "$NET" >/dev/null || failed=1
  ! mountpoint -q "$W/model" || umount "$W/model" || failed=1
  if "$DMSETUP" info "$MAPPER" >/dev/null 2>&1; then "$DMSETUP" --noudevsync remove "$MAPPER" || failed=1; fi
  # Kept until the rest is gone: running cleanup again needs params.env.
  [ "$failed" = 0 ] || die "cleanup left something behind (above); run it again"
  rm -f "$K/pair-container.json" "$K/params.env"
  log "done; the work directory stays"
  ;;
*)
  die "unknown phase $phase"
  ;;
esac
