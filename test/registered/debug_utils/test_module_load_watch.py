"""The module-load watch: the LD_PRELOAD shim (against a fake libcuda, on CPU)
sees CUDA loads whichever way a library reaches the driver, logs them only
after the serving mark, and can fail them; the Triton hook does the same for
Triton's kernel loads. Under Confidential Computing a load after warmup can
hang behind waiting GPU work, so a load the watch misses is a hang it cannot
explain."""

import json
import os
import shutil
import subprocess
import sys
import textwrap

import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cuda_load_shim")
pytestmark = pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")


@pytest.fixture(scope="module")
def libs(tmp_path_factory):
    from sglang.srt.debug_utils.module_load_watch import build_shim

    out = tmp_path_factory.mktemp("shim")
    cc = ["cc", "-O2", "-shared", "-fPIC"]
    fake = out / "libcuda.so.1"
    subprocess.run(
        cc + ["-Wl,-soname,libcuda.so.1", "-o", fake, f"{HERE}/fake_cuda.c"], check=True
    )
    os.symlink(fake, out / "libcuda.so")
    subprocess.run(
        cc
        + [
            "-o",
            out / "libfake_user.so",
            f"{HERE}/fake_user.c",
            f"-L{out}",
            "-lcuda",
            f"-Wl,-rpath,{out}",
        ],
        check=True,
    )
    subprocess.run(
        cc + ["-o", out / "libother.so", f"{HERE}/other_preload.c", "-ldl"], check=True
    )
    return {"dir": out, "shim": build_shim(str(out / "libshim.so")), "fake": str(fake)}


# Runs under LD_PRELOAD=shim: each way into the driver, before and after the mark.
_PROGRAM = textwrap.dedent(
    """
    import ctypes, json, os, sys
    fake = ctypes.CDLL(sys.argv[1])                    # dlopen + dlsym
    user = ctypes.CDLL(sys.argv[2])                    # links libcuda (like Triton)
    main = ctypes.CDLL(None)
    out = {}
    module = ctypes.c_void_p()
    out["before"] = fake.cuModuleLoadData(ctypes.byref(module), None)
    main.sglang_cuda_load_shim_set_serving(1)
    out["dlsym"] = fake.cuModuleLoadData(ctypes.byref(module), None)
    out["linked"] = user.fake_user_load()
    proto = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
    pfn = ctypes.c_void_p()
    get = fake.cuGetProcAddress_v2
    get.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int,
                    ctypes.c_ulonglong, ctypes.c_void_p]
    assert get(b"cuKernelGetFunction", ctypes.byref(pfn), 12080, 0, None) == 0
    func = ctypes.c_void_p()
    out["proc_address"] = proto(pfn.value)(ctypes.byref(func), None)
    assert get(b"cuMemAlloc", ctypes.byref(pfn), 12080, 0, None) == 0
    out["untracked"] = proto(pfn.value)(ctypes.byref(func), None)
    count = main.sglang_cuda_load_shim_count
    count.restype = ctypes.c_long
    out["counts"] = [count(0), count(1)]
    out["real_calls"] = fake.fake_cuda_calls()
    out["getppid"] = os.getppid() > 0
    print("RESULT " + json.dumps(out))
    """
)


def _run(libs, tmp_path, preload, **env):
    log = tmp_path / "loads"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _PROGRAM,
            libs["fake"],
            str(libs["dir"] / "libfake_user.so"),
        ],
        env=dict(
            os.environ, LD_PRELOAD=preload, SGLANG_CUDA_LOAD_SHIM_LOG=str(log), **env
        ),
        capture_output=True,
        text=True,
    )
    lines = []
    for path in tmp_path.glob("loads/cuda-loads.*"):
        lines += path.read_text().splitlines()
    result = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    return proc, (json.loads(result[0][7:]) if result else None), lines


def test_every_way_into_the_driver_is_seen_after_the_mark_only(libs, tmp_path):
    """dlsym on a dlopen'd libcuda, a library linked against it, and an entry
    point from cuGetProcAddress (the CUDA runtime's way); an untracked entry
    point is handed back as is. A second preload interposing with
    dlsym(RTLD_NEXT) still finds libc: the shim's dlsym keeps its caller."""
    preload = f"{libs['shim']}:{libs['dir'] / 'libother.so'}"
    proc, out, lines = _run(libs, tmp_path, preload)
    assert out is not None, proc.stderr
    assert out["before"] == out["dlsym"] == out["linked"] == out["proc_address"] == 0
    assert out["real_calls"] == 5 and out["getppid"], out
    assert out["counts"] == [1, 3], out  # the untracked cuMemAlloc counts nowhere
    exits = [l for l in lines if " exit " in l]
    assert [l.split(" exit ")[1].split()[0] for l in exits] == [
        "cuModuleLoadData",
        "cuModuleLoadData",
        "cuKernelGetFunction",
    ], lines
    assert all("serving=1" in l and "rc=0" in l for l in exits), lines
    # Each exit has its enter, logged before the real call (a hung call shows).
    assert len([l for l in lines if " enter " in l]) == 3, lines


def test_attribute_sets_are_seen_once_and_named(libs, tmp_path):
    """cuBLASLt loads a kernel at its first cuKernelSetAttribute (the vb12 and
    lane 4 hangs): it is logged after the mark, once per kernel (later sets of
    the same kernel pass through), named, with a native backtrace on request."""
    log_dir = tmp_path / "loads"
    program = textwrap.dedent(
        f"""
        import ctypes
        fake = ctypes.CDLL({libs["fake"]!r})
        set_attr = fake.cuKernelSetAttribute
        set_attr.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        set_attr(8, 1, 0x30, 0)  # before the mark: seen, not logged
        ctypes.CDLL(None).sglang_cuda_load_shim_set_serving(1)
        for _ in range(3):
            set_attr(8, 1, 0x3, 0)  # a new kernel after the mark: logged once
            set_attr(8, 1, 0x30, 0)  # seen before the mark: never logged
        func = ctypes.c_void_p()
        fake.cuKernelGetFunction(ctypes.byref(func), ctypes.c_void_p(0x3))
        fake.cuFuncSetAttribute(ctypes.c_void_p(0x40), 8, 1)
        print("RESULT", fake.fake_cuda_calls())
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", program],
        env=dict(
            os.environ,
            LD_PRELOAD=libs["shim"],
            SGLANG_CUDA_LOAD_SHIM_LOG=str(log_dir),
            SGLANG_CUDA_LOAD_SHIM_BACKTRACE="1",
        ),
        capture_output=True,
        text=True,
    )
    assert "RESULT 9" in proc.stdout, proc.stderr  # every call reached the driver
    (log,) = log_dir.iterdir()
    lines = log.read_text().splitlines()
    enters = [l.split(" enter ")[1] for l in lines if " enter " in l]
    assert enters == [
        "cuKernelSetAttribute nvjet_sm100_fake",
        "cuKernelGetFunction nvjet_sm100_fake",
        "cuFuncSetAttribute fake_function",
    ], lines
    backtraces = [l for l in lines if " bt " in l]
    assert len(backtraces) == 3 and all(
        "python" in l or "libffi" in l or "_ctypes" in l for l in backtraces
    ), backtraces


def test_fail_fast_refuses_a_load_after_the_mark(libs, tmp_path):
    proc, out, lines = _run(
        libs, tmp_path, libs["shim"], SGLANG_CUDA_LOAD_SHIM_FAIL="error"
    )
    assert out is not None, proc.stderr
    assert out["before"] == 0 and out["dlsym"] == out["linked"] == 800, out
    assert out["real_calls"] == 2, out  # the load before the mark and cuMemAlloc
    proc, out, lines = _run(
        libs, tmp_path, libs["shim"], SGLANG_CUDA_LOAD_SHIM_FAIL="abort"
    )
    assert proc.returncode != 0 and out is None
    assert any("abort" in l for l in lines), lines


def test_the_triton_hook_logs_and_fails_only_after_the_mark():
    from sglang.srt.debug_utils.module_load_watch import ModuleLoadWatch

    class NoShim:
        loaded = False

    loads = []
    watch = ModuleLoadWatch(fail=False, shim=NoShim())
    watch.on_triton_load("before", lambda: loads.append("before"))
    watch.set_serving()
    watch.on_triton_load("after", lambda: loads.append("after"))
    assert loads == ["before", "after"] and watch.triton_loads == 1
    strict = ModuleLoadWatch(fail=True, shim=NoShim())
    strict.on_triton_load("early", lambda: loads.append("early"))
    strict.set_serving()
    with pytest.raises(RuntimeError, match="late"):
        strict.on_triton_load("late", lambda: loads.append("late"))
    assert loads[-1] == "early"


def test_the_triton_hook_wraps_a_first_load_only(monkeypatch):
    """Through CompiledKernel._init_handles: a kernel already loaded (module
    set) is not a load."""
    pytest.importorskip("triton")
    from triton.compiler import compiler

    from sglang.srt.debug_utils import module_load_watch as mlw

    seen = []

    class Watch:
        def on_triton_load(self, name, load):
            seen.append(name)
            load()

    calls = []
    monkeypatch.setattr(
        compiler.CompiledKernel, "_init_handles", lambda self: calls.append(self.name)
    )
    monkeypatch.setattr(mlw, "_triton_hooked", False)
    mlw.install_triton_hook(Watch())

    class Kernel:
        name = "k"
        module = None

    kernel = Kernel()
    compiler.CompiledKernel._init_handles(kernel)
    kernel.module = object()
    compiler.CompiledKernel._init_handles(kernel)
    assert seen == ["k"] and calls == ["k", "k"]


def test_the_shim_writes_nothing_before_the_mark_and_in_its_own_directory(
    libs, tmp_path
):
    """Regression (lane boot: the launcher died with "File exists"): the shim,
    preloaded into a process that ran before the launcher, made log files in
    the launcher's output directory, which the launcher then refused to
    create. Before the serving mark it writes nothing, and it logs into a
    directory of its own (made at its first line), so the launcher's
    exist_ok=False creation works before and after the shim logs."""
    output_dir = tmp_path / "container-pd-20261127T000000Z"
    log_dir = tmp_path / "container-pd-20261127T000000Z.cuda-loads"
    program = textwrap.dedent(
        f"""
        import ctypes, os
        fake = ctypes.CDLL({libs["fake"]!r})
        module = ctypes.c_void_p()
        fake.cuModuleLoadData(ctypes.byref(module), None)  # before the mark
        assert not os.path.exists({str(log_dir)!r}), "a file before the mark"
        ctypes.CDLL(None).sglang_cuda_load_shim_set_serving(1)
        fake.cuModuleLoadData(ctypes.byref(module), None)
        assert os.listdir({str(log_dir)!r})
        os.makedirs({str(output_dir)!r}, exist_ok=False)  # the launcher
        print("RESULT ok")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", program],
        env=dict(
            os.environ, LD_PRELOAD=libs["shim"], SGLANG_CUDA_LOAD_SHIM_LOG=str(log_dir)
        ),
        capture_output=True,
        text=True,
    )
    assert "RESULT ok" in proc.stdout, proc.stderr
    assert sorted(os.listdir(tmp_path)) == sorted([output_dir.name, log_dir.name])
    (log,) = log_dir.iterdir()
    assert "serving mark" in log.read_text()


def test_only_the_scheduler_processes_get_the_shim(monkeypatch):
    """The shim goes into LD_PRELOAD only around a scheduler's start (spawn:
    the child execs with the environment of that moment), then the parent's
    LD_PRELOAD is back as it was."""
    from sglang.srt.debug_utils import module_load_watch as mlw

    monkeypatch.setenv("SGLANG_CUDA_LOAD_SHIM_PRELOAD", "/opt/shim.so")
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    with mlw.preload_into_subprocess():
        assert os.environ["LD_PRELOAD"] == "/opt/shim.so"
    assert "LD_PRELOAD" not in os.environ
    monkeypatch.setenv("LD_PRELOAD", "/other.so")
    with mlw.preload_into_subprocess():
        assert os.environ["LD_PRELOAD"] == "/opt/shim.so:/other.so"
    assert os.environ["LD_PRELOAD"] == "/other.so"
    monkeypatch.delenv("SGLANG_CUDA_LOAD_SHIM_PRELOAD")
    with mlw.preload_into_subprocess():
        assert os.environ["LD_PRELOAD"] == "/other.so"


def test_the_warmup_end_leaves_the_mark_to_an_external_writer(monkeypatch, tmp_path):
    """A CED prefill's own warmup ends before its side link and lane are up:
    with MARK=external the warmup's end writes nothing, and the launcher's
    mark (after warming the whole pair) is the one the schedulers wait for."""
    from sglang.srt.debug_utils import module_load_watch as mlw

    monkeypatch.setenv("SGLANG_MODULE_LOAD_WATCH", "1")
    monkeypatch.setenv("SGLANG_MODULE_LOAD_WATCH_DIR", str(tmp_path))
    monkeypatch.setenv("SGLANG_MODULE_LOAD_WATCH_MARK", "external")
    mlw.mark_serving(30000)
    assert not os.path.exists(mlw.mark_path(30000))
    monkeypatch.setenv("SGLANG_MODULE_LOAD_WATCH_MARK", "warmup")
    mlw.mark_serving(30000)
    assert os.path.exists(mlw.mark_path(30000))
