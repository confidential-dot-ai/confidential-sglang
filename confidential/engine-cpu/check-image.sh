#!/usr/bin/env bash
# Check the CPU engine image against the chart's worker contracts:
#   confidential/engine-cpu/check-image.sh IMAGE
# Runs the image as the chart does: uid 1001, read-only root filesystem, no
# network, no entrypoint (the image has none; the chart sets every command).
# Exits non-zero on the first failed check.
set -euo pipefail
image=${1:?usage: check-image.sh IMAGE}

# Image configuration: no entrypoint or command, the chart's user, HOME, CPU env.
config=$(docker image inspect --format '{{json .Config}}' "$image")
python3 - "$config" <<'PY'
import json, sys
config = json.loads(sys.argv[1])
assert not config.get("Entrypoint"), f"image has an entrypoint: {config.get('Entrypoint')}"
assert not config.get("Cmd"), f"image has a command: {config.get('Cmd')}"
assert config.get("User") == "1001:1001", f"user is {config.get('User')!r}, not 1001:1001"
env = dict(item.split("=", 1) for item in config.get("Env") or [])
assert env.get("HOME") == "/tmp", f"HOME is {env.get('HOME')!r}"
assert env.get("SGLANG_USE_CPU_ENGINE") == "1", f"SGLANG_USE_CPU_ENGINE is {env.get('SGLANG_USE_CPU_ENGINE')!r}"
assert "libtcmalloc.so.4" in env.get("LD_PRELOAD", ""), f"LD_PRELOAD missing libtcmalloc: {env.get('LD_PRELOAD')!r}"
print("config: no entrypoint/cmd, user 1001:1001, HOME=/tmp, SGLANG_USE_CPU_ENGINE=1")
PY

docker run --rm --network=none --read-only --tmpfs /tmp --user 1001:1001 \
  --entrypoint /bin/sh "$image" -euc '
test "$(id -u):$(id -g)" = 1001:1001
test "$HOME" = /tmp

# Helpers at the paths the chart runs them by.
for f in /usr/local/bin/wait-for-model /usr/local/bin/fetch-model /opt/sglang-cpu/bin/python; do
  test -x "$f" || { echo "missing executable $f" >&2; exit 1; }
done
for f in /usr/local/bin/private_log_sink.py /opt/sglang/SOURCE_RECORD.json \
         /usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 \
         /usr/lib/x86_64-linux-gnu/libtbbmalloc.so \
         /opt/sglang-cpu/lib/libiomp5.so; do
  test -r "$f" || { echo "missing file $f" >&2; exit 1; }
done
command -v curl >/dev/null
command -v python3 >/dev/null
if command -v uv >/dev/null; then echo "uv is in the image (build time only)" >&2; exit 1; fi
test "$(readlink -f "$(command -v python3)")" = "$(readlink -f /opt/sglang-cpu/bin/python)" \
  || { echo "python3 on PATH is not /opt/sglang-cpu/bin/python" >&2; exit 1; }

/usr/local/bin/wait-for-model --help >/dev/null
/usr/local/bin/fetch-model --help >/dev/null

python3 -B - <<PY
import pathlib, torch, sgl_kernel
from sgl_kernel.load_utils import _cpu_has_avx512f

# CPU kernel extension is present; on AVX-512 hosts it also loads cleanly.
assert list(pathlib.Path(sgl_kernel.__file__).parent.glob("common_ops*.so")), "sgl_kernel common_ops .so missing"
if _cpu_has_avx512f():
    assert hasattr(torch.ops.sgl_kernel, "convert_weight_packed"), "sgl_kernel CPU ops missing"

# HTTP policy (harden_http.py --variant pd): serving routes only, no docs.
import sglang.srt.entrypoints.http_server as http
paths = sorted({p for r in http.app.routes if (p := getattr(r, "path", None))})
for banned in ("/flush_cache", "/update_weights_from_disk", "/start_profile", "/openapi.json",
               "/docs", "/redoc", "/abort_request", "/set_internal_state", "/configure_logging",
               "/scale_elastic_ep", "/plugin_weight_update", "/get_hicache_l3_cache_layout"):
    assert banned not in paths, banned
for needed in ("/health", "/v1/chat/completions", "/v1/completions", "/v1/models", "/generate"):
    assert needed in paths, needed
assert http.app.openapi_url is None and http.app.docs_url is None and http.app.redoc_url is None
sglang = pathlib.Path(http.__file__).resolve().parents[2]
src = lambda rel: (sglang / rel).read_text()
assert "only the hardened Python HTTP frontend" in src("launch_server.py")
assert "This image does not log or dump request data" in src("srt/entrypoints/http_server.py")
# Media policy (harden_media.py): inline media only.
assert "def inline_media_container" in src("srt/multimodal/media_io.py")
assert "def download_remote_media(url: str, timeout: float) -> bytes:\n    raise ValueError" in src("srt/multimodal/media_io.py")
# Listener policy (harden_dist.py): loopback internal listeners, single node.
assert "_pin_listeners_to_loopback(dist_port)" in src("srt/distributed/bootstrap.py")
assert "_refuse_non_local_listeners(resolving_view(server_args))" in src("srt/entrypoints/engine.py")
print("routes:", len(paths), " ".join(paths))
PY
'
echo "engine-cpu check-image: OK"
