"""kill_process_tree never SIGKILLs a child holding a GPU.

SIGKILL of a process holding a CUDA context has left the confidential VMs'
driver in NV_ERR_NO_MEMORY until a reboot. A child with a GPU device open gets
SIGTERM and a bounded wait (and stays if it does not exit); every other child
is SIGKILLed as before. A scheduler's SIGTERM lets its GPU work finish first."""

import os
import subprocess
import sys
import time

from sglang.srt.environ import envs
from sglang.srt.utils import process as process_utils
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_SLEEPER = "import time\nwhile True: time.sleep(0.1)\n"
_IGNORES_TERM = (
    "import signal, time\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "while True: time.sleep(0.1)\n"
)


def _spawn(code):
    return subprocess.Popen([sys.executable, "-c", code])


def test_gpu_children_get_sigterm_and_others_sigkill(monkeypatch, tmp_path):
    from sglang.srt.disaggregation import ced_pair_stop

    monkeypatch.setattr(ced_pair_stop, "_marker_dir", lambda: str(tmp_path))
    plain = _spawn(_SLEEPER)
    gpu = _spawn(_SLEEPER)
    stubborn = _spawn(_IGNORES_TERM)
    time.sleep(0.5)
    holders = {gpu.pid, stubborn.pid}
    monkeypatch.setattr(process_utils, "holds_gpu", lambda pid: pid in holders)
    try:
        with envs.SGLANG_KILL_TREE_GPU_WAIT_S.override(1.0):
            process_utils.kill_process_tree(
                os.getpid(), include_parent=False, wait_timeout=10
            )
        assert plain.wait(timeout=5) == -9
        assert gpu.wait(timeout=5) == -15
        # Still alive after the bounded wait: left running, never SIGKILLed.
        assert stubborn.poll() is None
    finally:
        for proc in (plain, gpu, stubborn):
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def test_a_scheduler_sigterm_marks_the_server_first_and_never_waits_on_a_peer(
    monkeypatch, tmp_path
):
    """A SIGTERMed rank must take its server down at once: the SIGTERM exit
    writes the server's stop marker first, drains the GPU (bounded), and exits
    143. It never aborts a communicator (on a CED decode, ncclCommAbort waited
    forever on a gone TP peer and wedged the pair), however that would block."""
    import threading

    from sglang.srt.disaggregation import ced_pair_stop
    from sglang.srt.managers import scheduler
    from sglang.srt.utils import watchdog

    monkeypatch.setattr(ced_pair_stop, "_marker_dir", lambda: str(tmp_path))
    order = []
    blocked = threading.Event()

    def abort_that_blocks():
        order.append("abort")
        blocked.wait()

    monkeypatch.setattr(watchdog, "_abort_pynccl_communicators", abort_that_blocks)
    monkeypatch.setattr(
        ced_pair_stop,
        "quiesce_gpu",
        lambda: order.append(
            "quiesce after marker"
            if ced_pair_stop.read_pair_lost(os.getppid()) is not None
            else "quiesce before marker"
        ),
    )
    handler = threading.Thread(
        target=scheduler._exit_after_quiescing_gpu,
        args=(15, None),
        kwargs={"exit_process": order.append},
        daemon=True,
    )
    handler.start()
    handler.join(timeout=5)
    blocked.set()
    assert not handler.is_alive()
    assert order == ["quiesce after marker", 143]
    assert "received signal 15" in ced_pair_stop.read_pair_lost(os.getppid())


def test_a_scheduler_sigterm_in_its_servers_orderly_stop_is_not_a_failure(
    monkeypatch, tmp_path
):
    """A deliberate docker stop must exit 0: the server's own orderly stop
    (kill_process_tree SIGTERMing its GPU children) leaves the orderly-stop
    marker first, and a scheduler SIGTERMed then does not mark its server
    failed."""
    from sglang.srt.disaggregation import ced_pair_stop
    from sglang.srt.managers import scheduler

    monkeypatch.setattr(ced_pair_stop, "_marker_dir", lambda: str(tmp_path))
    monkeypatch.setattr(ced_pair_stop, "quiesce_gpu", lambda: True)
    ced_pair_stop.mark_orderly_stop(os.getppid())
    exits = []
    scheduler._exit_after_quiescing_gpu(15, None, exit_process=exits.append)
    assert exits == [143]
    assert ced_pair_stop.read_pair_lost(os.getppid()) is None


def test_kill_process_tree_marks_an_orderly_stop_before_sigterming_gpu_children(
    monkeypatch, tmp_path
):
    from sglang.srt.disaggregation import ced_pair_stop

    monkeypatch.setattr(ced_pair_stop, "_marker_dir", lambda: str(tmp_path))
    gpu = _spawn(_SLEEPER)
    time.sleep(0.3)
    seen = []
    monkeypatch.setattr(process_utils, "holds_gpu", lambda pid: pid == gpu.pid)
    monkeypatch.setattr(
        process_utils,
        "_stop_gpu_children",
        lambda children: seen.append(ced_pair_stop.orderly_stop(os.getpid())),
    )
    try:
        process_utils.kill_process_tree(
            os.getpid(), include_parent=False, wait_timeout=10
        )
        assert seen == [True]
    finally:
        gpu.kill()
        gpu.wait()


def test_kill_process_tree_marks_an_orderly_stop_with_no_gpu_child(
    monkeypatch, tmp_path
):
    """The server's subprocess watchdog reads the orderly-stop marker too: a
    tree stopped after its schedulers are gone (only a detokenizer left) is
    still an orderly stop, not a crash."""
    from sglang.srt.disaggregation import ced_pair_stop

    monkeypatch.setattr(ced_pair_stop, "_marker_dir", lambda: str(tmp_path))
    monkeypatch.setattr(process_utils, "holds_gpu", lambda pid: False)
    child = _spawn(_SLEEPER)
    time.sleep(0.3)
    process_utils.kill_process_tree(os.getpid(), include_parent=False, wait_timeout=10)
    assert child.wait(timeout=10) == -9
    assert ced_pair_stop.orderly_stop(os.getpid())


def test_a_scheduler_that_raised_marks_its_server_and_exits_nonzero(
    monkeypatch, tmp_path
):
    """A1: both decode schedulers raised (a pool check) and the server process
    kept answering, then exited 0. A scheduler whose loop raised returned
    normally (exit code 0, which the server's subprocess watchdog skips), and
    its SIGQUIT to a uvicorn multi-worker server is dropped. It now leaves the
    server's stop marker first, and exits 1."""
    import pytest

    from sglang.srt.disaggregation import ced_pair_stop
    from sglang.srt.managers import scheduler
    from sglang.srt.utils import pair_progress

    signals = []
    monkeypatch.setattr(ced_pair_stop, "_marker_dir", lambda: str(tmp_path))
    parent = type(
        "Parent",
        (),
        {"pid": 4242, "send_signal": lambda self, sig: signals.append(sig)},
    )()
    monkeypatch.setattr(pair_progress, "initialize", lambda rank: None)
    for name in ("load_plugins", "publish", "configure_scheduler_process"):
        monkeypatch.setattr(scheduler, name, lambda *a, **k: None)
    monkeypatch.setattr(scheduler, "resolve_spawn_dp_rank", lambda dp_rank: dp_rank)
    monkeypatch.setattr(scheduler, "spawn_world_rank", lambda *a, **k: 0)
    monkeypatch.setattr(
        scheduler.psutil,
        "Process",
        lambda: type("P", (), {"parent": lambda s: parent})(),
    )
    monkeypatch.setattr(scheduler.signal, "signal", lambda *a: None)
    monkeypatch.setattr(
        scheduler, "get_observability", lambda: type("O", (), {"enable_trace": False})
    )

    def raising_scheduler(*args):
        raise RuntimeError("pool memory leak detected!")

    monkeypatch.setattr(scheduler, "Scheduler", raising_scheduler)
    server_args = type("Args", (), {"tp_size": 1})()
    with pytest.raises(SystemExit) as exited:
        scheduler.run_scheduler_process(server_args, None, 0, 0, 0, None, None)
    assert exited.value.code == 1
    assert signals == [scheduler.signal.SIGQUIT]
    assert "pool memory leak detected" in ced_pair_stop.read_pair_lost(4242)
