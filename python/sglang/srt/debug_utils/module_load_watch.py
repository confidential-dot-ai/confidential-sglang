"""Find the CUDA module loads that warmup missed (SGLANG_MODULE_LOAD_WATCH).

Under Confidential Computing a runtime module load blocks behind any GPU work
that waits on another process (a pending NCCL recv, a spinning kernel) while it
holds the driver lock, so every kernel a server loads after warmup is a stall
or a hang waiting to happen. Two sources report them:

- Triton: CompiledKernel._init_handles, wrapped, logs each kernel it loads
  (name, thread, time inside, a short Python stack).
- Everything else (cuBLAS, the CUDA runtime's lazy loading, other JIT libraries):
  the LD_PRELOAD shim cuda_load_shim/cuda_load_shim.c, which logs from C (with
  the thread id; this module writes the process's thread ids and names into the
  same log at the mark, to correlate). The image builds it at SHIM_PATH;
  SGLANG_CUDA_LOAD_SHIM_PRELOAD names it, and the engine preloads it into the
  scheduler processes only (preload_into_subprocess), not the launcher's.

Both log only after the serving mark: the warmups' end (execute_warmups) writes
a mark file for the server's port, and each scheduler process polls for it.
SGLANG_MODULE_LOAD_WATCH_FAIL makes a Triton load after the mark raise
(staging); the shim's own fail-fast is SGLANG_CUDA_LOAD_SHIM_FAIL.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import subprocess
import threading
import time
import traceback
from typing import Callable, Optional

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Built by confidential/engine/Dockerfile.
SHIM_PATH = "/opt/sglang/lib/libsglang_cuda_load_shim.so"

_SHIM_SOURCE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "cuda_load_shim", "cuda_load_shim.c"
)


def build_shim(out_path: str, compiler: str = "cc") -> str:
    """Compile the LD_PRELOAD shim (a C compiler and libdl are all it needs)."""
    subprocess.run(
        [
            compiler,
            "-O2",
            "-shared",
            "-fPIC",
            "-o",
            out_path,
            _SHIM_SOURCE,
            "-ldl",
            "-lpthread",
        ],
        check=True,
    )
    return out_path


@contextlib.contextmanager
def preload_into_subprocess():
    """Around a scheduler process's start (spawn: the child execs with this
    environment): LD_PRELOAD the shim named by SGLANG_CUDA_LOAD_SHIM_PRELOAD."""
    shim = envs.SGLANG_CUDA_LOAD_SHIM_PRELOAD.get()
    if not shim:
        yield
        return
    before = os.environ.get("LD_PRELOAD")
    os.environ["LD_PRELOAD"] = shim if not before else f"{shim}:{before}"
    try:
        yield
    finally:
        if before is None:
            del os.environ["LD_PRELOAD"]
        else:
            os.environ["LD_PRELOAD"] = before


def mark_path(server_port: int) -> str:
    return os.path.join(
        envs.SGLANG_MODULE_LOAD_WATCH_DIR.get(), f"sglang-serving-{server_port}"
    )


def mark_serving(server_port: int) -> None:
    """The warmups ended: this server's schedulers start watching (unless an
    outside process marks: SGLANG_MODULE_LOAD_WATCH_MARK=external, e.g. the
    DSV4.1 launcher after its pair warmup)."""
    if (
        not envs.SGLANG_MODULE_LOAD_WATCH.get()
        or envs.SGLANG_MODULE_LOAD_WATCH_MARK.get() == "external"
    ):
        return
    with open(mark_path(server_port), "w") as f:
        f.write(f"{os.getpid()} {time.time():.3f}\n")
    logger.info("Module load watch: serving mark %s", mark_path(server_port))


class _Shim:
    """The LD_PRELOAD shim's controls, when it is loaded in this process."""

    def __init__(self):
        main = ctypes.CDLL(None)
        try:
            self._set = main.sglang_cuda_load_shim_set_serving
            self._count = main.sglang_cuda_load_shim_count
            self._note = main.sglang_cuda_load_shim_note
        except AttributeError:
            self._set = None
            return
        self._count.restype = ctypes.c_long
        self._note.argtypes = [ctypes.c_char_p]

    @property
    def loaded(self) -> bool:
        return self._set is not None

    def set_serving(self) -> None:
        self._set(1)

    def count(self, after: bool) -> int:
        return int(self._count(1 if after else 0))

    def note(self, line: str) -> None:
        self._note(line.encode())


class ModuleLoadWatch:
    """One process's watch: the Triton hook, the shim's mark, the counts."""

    def __init__(self, *, fail: bool, shim: Optional[_Shim] = None):
        self.serving = False
        self.fail = fail
        self.triton_loads = 0
        self._shim = shim if shim is not None else _Shim()
        self._lock = threading.Lock()

    @property
    def shim_loaded(self) -> bool:
        return self._shim.loaded

    def set_serving(self) -> None:
        from sglang.srt.layers import eager_gemm_shapes

        if self.serving:
            return
        self.serving = True
        eager_gemm_shapes.set_serving()
        threads = ", ".join(
            f"{t.native_id}={t.name}" for t in threading.enumerate() if t.native_id
        )
        if self._shim.loaded:
            self._shim.set_serving()
            self._shim.note(f"threads {threads}")
        logger.info(
            "Module load watch: serving (pid %d; shim %s, %d loads before; "
            "Triton hook on; threads %s)",
            os.getpid(),
            "loaded" if self._shim.loaded else "not loaded",
            self._shim.count(after=False) if self._shim.loaded else -1,
            threads,
        )

    def on_triton_load(self, name: str, load: Callable[[], None]) -> None:
        """Run ``load`` (a kernel's first _init_handles), logging it after the mark."""
        if not self.serving:
            load()
            return
        stack = "".join(traceback.format_stack(limit=12)[:-2])
        thread = threading.current_thread()
        if self.fail:
            raise RuntimeError(
                f"Triton kernel {name} loaded after warmup on thread {thread.name} "
                "(SGLANG_MODULE_LOAD_WATCH_FAIL)"
            )
        start = time.monotonic()
        try:
            load()
        finally:
            took = time.monotonic() - start
            with self._lock:
                self.triton_loads += 1
            logger.warning(
                "Module load after warmup: Triton kernel %s, thread %s (%d), %.1f ms "
                "inside; stack:\n%s",
                name,
                thread.name,
                thread.native_id,
                took * 1e3,
                stack,
            )
            if self._shim.loaded:
                self._shim.note(f"triton {name} {took * 1e3:.1f} ms")


_watch: Optional[ModuleLoadWatch] = None
_triton_hooked = False


def install_triton_hook(watch: ModuleLoadWatch) -> None:
    """Wrap CompiledKernel._init_handles (in every Triton 3.x): a kernel whose
    module is not loaded yet goes through the watch."""
    global _triton_hooked
    from triton.compiler.compiler import CompiledKernel

    if _triton_hooked:
        return
    _triton_hooked = True
    original = CompiledKernel._init_handles

    def _init_handles(self):
        if self.module is not None:
            return original(self)
        watch.on_triton_load(self.name, lambda: original(self))

    CompiledKernel._init_handles = _init_handles


def start(server_port: int) -> Optional[ModuleLoadWatch]:
    """In a scheduler process, before warmup: hook Triton, drop a stale mark,
    and wait for this server's mark on a thread."""
    global _watch
    if not envs.SGLANG_MODULE_LOAD_WATCH.get() or _watch is not None:
        return _watch
    _watch = ModuleLoadWatch(fail=envs.SGLANG_MODULE_LOAD_WATCH_FAIL.get())
    install_triton_hook(_watch)
    path = mark_path(server_port)
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    threading.Thread(
        target=_wait_for_mark,
        args=(_watch, path),
        name="module-load-watch",
        daemon=True,
    ).start()
    logger.info(
        "Module load watch on (shim %s); waiting for %s",
        "loaded"
        if _watch.shim_loaded
        else "not loaded (LD_PRELOAD it for non-Triton loads)",
        path,
    )
    return _watch


def _wait_for_mark(watch: ModuleLoadWatch, path: str) -> None:
    while not os.path.exists(path):
        time.sleep(0.5)
    watch.set_serving()


if __name__ == "__main__":
    import sys

    # python -m sglang.srt.debug_utils.module_load_watch build OUT.so
    assert len(sys.argv) == 3 and sys.argv[1] == "build", sys.argv
    print(build_shim(sys.argv[2]))
