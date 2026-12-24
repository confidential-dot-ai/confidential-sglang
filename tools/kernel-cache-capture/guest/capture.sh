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
PAIR=kernel-cache-pair
ROUTER=kernel-cache-router
MAPPER=c8s-verity-capture-model
mkdir -p "$W/logs"
log() { printf '%s %s %s\n' "$(date -u +%FT%TZ)" "$phase" "$*" | tee -a "$W/logs/phases.log" >&2; }
die() { log "error: $*"; exit 1; }
in_engine() { # run a command in the engine image without network or GPU
  docker run --rm --network none --user 0:0 --entrypoint "$PAIR_PYTHON" "$@"
}

case $phase in
health)
  # A wedged driver hangs nvidia-smi and keeps docker from starting: restart the builder then.
  gpus=$(timeout 60 nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)
  [ "${gpus:-0}" -gt 0 ] || die "nvidia-smi lists no GPU within 60 s (driver not ready; restart the builder)"
  timeout 60 docker info >/dev/null 2>&1 || die "docker does not answer within 60 s"
  [ -e /var/run/cdi/nvidia.yaml ] || [ -e /etc/cdi/nvidia.yaml ] || die "no NVIDIA CDI spec"
  [ -b "$MODEL_DEVICE" ] || die "$MODEL_DEVICE is not a block device"
  timeout 60 nvidia-smi --query-gpu=name,driver_version --format=csv,noheader > "$W/logs/gpus.csv"
  log "ok: $gpus GPUs, $(head -1 "$W/logs/gpus.csv")"
  ;;
fingerprint)
  log "pull $ENGINE"
  docker pull -q "$ENGINE" >/dev/null
  in_engine --mount "type=bind,src=$K,dst=/kit,readonly" "$ENGINE" /kit/fingerprint.py > "$W/fingerprint.json"
  log "kernel fingerprint $(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["fingerprint"])' "$W/fingerprint.json")"
  ;;
prepare)
  # The model gate accepts only a c8s dm-verity mapping of the pinned root. Every read through the
  # mapping is checked against that root, so no full-disk scan is needed.
  if ! "$DMSETUP" info "$MAPPER" >/dev/null 2>&1; then
    mm=$(lsblk -dno MAJ:MIN "$MODEL_DEVICE" | tr -d ' ')
    "$DMSETUP" --noudevsync create "$MAPPER" --readonly --uuid "C8S-VERITY-$VERITY_ROOT-capture-model" --table \
      "0 $((VERITY_DATA_BLOCKS * 8)) verity 1 $mm $mm 4096 4096 $VERITY_DATA_BLOCKS $((VERITY_HASH_OFFSET / 4096)) sha256 $VERITY_ROOT $VERITY_SALT"
    "$DMSETUP" --noudevsync mknodes
  fi
  "$DMSETUP" table "$MAPPER" | grep -q " $VERITY_ROOT $VERITY_SALT\$" || die "$MAPPER is not a mapping of the pinned root"
  mkdir -p "$W/model"
  mountpoint -q "$W/model" || mount -t erofs -o ro "/dev/mapper/$MAPPER" "$W/model"
  log "model mounted at $W/model"
  ;;
start)
  [ ! -e "$W/runtime-tmp" ] || die "$W/runtime-tmp exists: use a new work directory for a clean capture"
  mkdir -p "$W/runtime-tmp" "$W/capture"
  chown "$PAIR_UID:$PAIR_UID" "$W/runtime-tmp" "$W/capture"
  docker rm -f "$PAIR" >/dev/null 2>&1 || true
  docker run -d --name "$PAIR" --user "$PAIR_UID:$PAIR_UID" --hostname "$PAIR_HOSTNAME" \
    --cap-drop ALL --security-opt no-new-privileges --ipc private --shm-size 64g \
    --device nvidia.com/gpu=all --network host --stop-timeout "$STOP_TIMEOUT" \
    --mount "type=bind,src=$W/model,dst=$MODEL_PATH,readonly" \
    --mount type=bind,src=/sys/dev/block,dst=/sys/dev/block,readonly \
    --mount type=bind,src=/sys/devices/virtual/block,dst=/sys/devices/virtual/block,readonly \
    --mount "type=bind,src=$W/runtime-tmp,dst=/tmp" \
    --mount "type=bind,src=$W/capture,dst=/capture" \
    --mount "type=bind,src=$K,dst=/kit,readonly" \
    --entrypoint "$PAIR_PYTHON" "$ENGINE" /kit/run_pair.py --spec /kit/pair-container.json --logs /capture >/dev/null
  log "pair started"
  ;;
status)
  state=$(docker inspect -f '{{.State.Status}} {{.State.ExitCode}}' "$PAIR" 2>/dev/null || echo missing)
  case $state in
  running*)
    code=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$STATUS_PORT/readyz" || true)
    if [ "$code" = 200 ]; then echo ready; else echo "starting (readyz $code)"; fi
    ;;
  *) echo "pair $state" ;;
  esac
  ;;
smoke)
  docker rm -f "$ROUTER" >/dev/null 2>&1 || true
  # URLs and ports only (capture.py smoke_router), so words split on spaces.
  read -r -a router_args <<< "$SMOKE_ROUTER_ARGS"
  docker run -d --name "$ROUTER" --network host --user "$PAIR_UID:$PAIR_UID" --cap-drop ALL \
    --security-opt no-new-privileges --entrypoint "$PAIR_PYTHON" "$ENGINE" -m sglang_router.launch_router \
    --pd-disaggregation "${router_args[@]}" --host 127.0.0.1 --port 18000 \
    --prometheus-host 127.0.0.1 --prometheus-port 19100 >/dev/null
  body=$(python3 -c 'import json,sys; print(json.dumps({"model": sys.argv[1], "temperature": 0, "max_tokens": 32,
    "messages": [{"role": "user", "content": "Reply with exactly: kernel cache capture"}],
    "chat_template_kwargs": {"thinking": False}}))' "$SMOKE_MODEL")
  for _ in $(seq 60); do
    if curl -sf -m 300 -H 'Content-Type: application/json' -d "$body" \
      http://127.0.0.1:18000/v1/chat/completions > "$W/logs/smoke.json"; then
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
  docker stop -t "$STOP_TIMEOUT" "$PAIR" >/dev/null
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
  layout_sha=$(in_engine "$ENGINE" -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' \
    "/opt/sglang/layouts/$PLAN.json" || echo none)
  python3 - "$W" "$REVISION" "$layout_sha" <<'PY'
import hashlib, importlib.util, json, sys
from pathlib import Path
work, revision, layout_sha = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
raw = (work / "manifest.json").read_bytes()
manifest = json.loads(raw)
assert manifest["immutable_revision"] == revision, manifest["immutable_revision"]
files = manifest["files"]
spec = importlib.util.spec_from_file_location("fingerprint", work / "kit/fingerprint.py")
fingerprint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fingerprint)
unmapped = sorted({f["path"].split("/")[0] for f in files} - set(fingerprint.CACHE_DIRS))
if unmapped:
    sys.exit(f"the seed has cache directories that fingerprint.py CACHE_DIRS does not name: {unmapped}")
(work / "seed-files.txt").write_bytes(b"".join(f["path"].encode() + b"\0" for f in files))
summary = {
    "revision": revision,
    "fingerprint": json.loads((work / "fingerprint.json").read_text())["fingerprint"],
    "manifest_sha256": hashlib.sha256(raw).hexdigest(),
    "files": len(files),
    "bytes": sum(f["size"] for f in files),
    "empty_files": sum(1 for f in files if f["size"] == 0),
    "layout_sha256": layout_sha,
    "materialized_symlinks": json.loads((work / "logs/snapshot.json").read_text()),
    "differences": json.loads((work / "kit/differences.json").read_text()),
    "gpus": (work / "logs/gpus.csv").read_text().splitlines(),
    "phases": (work / "logs/phases.log").read_text().splitlines(),
}
(work / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
print(revision, summary["files"], summary["bytes"], file=sys.stderr)
PY
  tar -C "$W/seed" --null -T "$W/seed-files.txt" -cf "$W/seed.tar"
  log "seed $(wc -c < "$W/seed.tar") bytes"
  ;;
logs)
  docker logs --timestamps "$PAIR" > "$W/logs/pair.log" 2>&1 || true
  parts=(logs)
  [ ! -d "$W/capture" ] || parts+=(capture)
  tar -C "$W" -czf "$W/logs.tar.gz" "${parts[@]}"
  ;;
cleanup)
  docker rm -f "$ROUTER" "$PAIR" >/dev/null 2>&1 || true
  ! mountpoint -q "$W/model" || umount "$W/model"
  ! "$DMSETUP" info "$MAPPER" >/dev/null 2>&1 || "$DMSETUP" --noudevsync remove "$MAPPER"
  log "done; the work directory stays"
  ;;
*)
  die "unknown phase $phase"
  ;;
esac
