#!/usr/bin/env bash
# Launcher flags that carry this container's worker knobs into both workers:
# launch.py's clean_environment drops every SGLANG_* variable from the worker
# environment, so a knob exported here reaches a server only as
# --prefill-env/--decode-env KEY=VALUE. Prints one argument per line.
#
# CUDA_LOAD_SHIM=1 (entrypoint.sh pd) adds the module-load watch's variables;
# the knobs below go through when set (unset ones keep their defaults).
set -euo pipefail

if [[ "${CUDA_LOAD_SHIM:-0}" == 1 ]]; then
    # Log CUDA module loads after warmup (debug_utils/module_load_watch.py). The
    # engine preloads the shim into its scheduler processes only, and the shim
    # makes its own log directory, beside OUTPUT_DIR (which the launcher creates
    # and refuses to find already there), at its first line, after the mark.
    shim="${CUDA_LOAD_SHIM_PATH:-/opt/sglang/lib/libsglang_cuda_load_shim.so}"
    if [[ ! -f "$shim" && "${CUDA_LOAD_SHIM_BUILD:-0}" == 1 ]]; then
        shim=/tmp/sglang-cuda-load-shim.so  # dev: an image without it
        python -m sglang.srt.debug_utils.module_load_watch build "$shim" >/dev/null
    fi
    if [[ ! -f "$shim" ]]; then
        echo "CUDA_LOAD_SHIM=1 but no $shim (CUDA_LOAD_SHIM_BUILD=1 builds one)" >&2
        exit 1
    fi
    export SGLANG_CUDA_LOAD_SHIM_PRELOAD="$shim"
    export SGLANG_MODULE_LOAD_WATCH=1
    export SGLANG_CUDA_LOAD_SHIM_LOG="${SGLANG_CUDA_LOAD_SHIM_LOG:-${OUTPUT_DIR:?}.cuda-loads}"
    echo "CUDA load shim $shim into the schedulers, log $SGLANG_CUDA_LOAD_SHIM_LOG/" >&2
    # The launcher marks serving once the whole pair is warm (its pair warmup).
    printf -- '--serving-mark-dir\n%s\n' "${SGLANG_MODULE_LOAD_WATCH_DIR:-/dev/shm}"
fi

FORWARD=(
    # Diagnostics: every KV index message of the PD bootstrap, per room.
    SGLANG_LOG_DISAGG_KV_INDICES
    # How long a stop waits for a process holding a GPU before giving up on it.
    SGLANG_KILL_TREE_GPU_WAIT_S
    # Test hook: a decode scheduler raises while <dir>/decode-fail.tp<rank> exists.
    SGLANG_TEST_DECODE_FAIL_DIR
    # Boot warmups (deepseek_v4_warmup.py), on by default: off for A/B runs.
    SGLANG_OPT_DSV41_WARM_LIVE_ROW_GEMMS
    SGLANG_OPT_DSV41_WARM_MOE_TILES
    SGLANG_OPT_DSV41_WARM_TORCH_OPS
    SGLANG_DSV41_WARM_LIVE_ROW_GEMMS_MAX_ROWS
    # Module-load watch (debug_utils/module_load_watch.py) and its C shim.
    SGLANG_MODULE_LOAD_WATCH
    SGLANG_MODULE_LOAD_WATCH_FAIL
    SGLANG_MODULE_LOAD_WATCH_DIR
    SGLANG_MODULE_LOAD_WATCH_MARK
    SGLANG_CUDA_LOAD_SHIM_PRELOAD
    SGLANG_CUDA_LOAD_SHIM_LOG
    SGLANG_CUDA_LOAD_SHIM_ALL
    SGLANG_CUDA_LOAD_SHIM_FAIL
    SGLANG_CUDA_LOAD_SHIM_BACKTRACE
)

for name in "${FORWARD[@]}"; do
    if [[ -n "${!name+set}" ]]; then
        for role in prefill decode; do
            printf -- '--%s-env\n%s=%s\n' "$role" "$name" "${!name}"
        done
        echo "worker env: $name=${!name}" >&2
    fi
done
