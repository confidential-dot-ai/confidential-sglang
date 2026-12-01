"""A server whose scheduler dies, raises or is SIGTERMed outside an orderly
stop fails /health at once, stops without a drain, and exits nonzero, also
under uvicorn's multi-worker supervisor (ced_pair_stop's markers)."""

import os

import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def test_the_server_stops_fast_and_nonzero_on_a_lost_pair_marker(monkeypatch, tmp_path):
    """The server process, SIGTERMed by a scheduler that lost the pair, skips
    the drain, asks the schedulers to shut down, waits for them without killing
    any, and exits EXIT_PAIR_LOST; an ordinary SIGTERM (no marker) takes the
    usual path."""
    import asyncio
    import os
    from types import SimpleNamespace

    from sglang.srt.disaggregation import ced_pair_stop
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    monkeypatch.setattr(ced_pair_stop, "_marker_dir", lambda: str(tmp_path))
    sent, exits = [], []
    manager = SimpleNamespace(
        _subprocess_watchdog=None, _dispatch_to_scheduler=sent.append
    )
    stop = TokenizerManager._stop_on_server_marker
    assert not asyncio.run(stop(manager, exit_process=exits.append))
    ced_pair_stop.mark_pair_lost(os.getpid(), "side link rank 0: rank 2 exited")
    assert asyncio.run(
        stop(manager, wait_s=1.0, health_hold_s=0.0, exit_process=exits.append)
    )
    assert exits == [ced_pair_stop.EXIT_PAIR_LOST] and len(sent) == 1
    # Left for the launcher, which tears the pair down on it.
    assert os.path.exists(ced_pair_stop.marker_path(os.getpid()))


def test_a_marker_left_under_a_reused_pid_does_not_stop_a_new_server(
    monkeypatch, tmp_path
):
    """A pair-lost marker from an earlier process with this pid must not make a
    new server stop at its first SIGTERM check: the server clears its own pid's
    marker before it starts its schedulers."""
    import asyncio
    import os
    from types import SimpleNamespace

    from sglang.srt.disaggregation import ced_pair_stop
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    monkeypatch.setattr(ced_pair_stop, "_marker_dir", lambda: str(tmp_path))
    ced_pair_stop.mark_pair_lost(os.getpid(), "an earlier process")

    class Launched(Exception):
        pass

    def no_schedulers(*args, **kwargs):
        raise Launched

    monkeypatch.setattr("sglang.srt.entrypoints.engine.get_parallel", no_schedulers)
    try:
        Engine._launch_scheduler_processes(
            server_args=None, port_args=None, run_scheduler_process_func=None
        )
    except Launched:
        pass
    assert ced_pair_stop.read_pair_lost(os.getpid()) is None
    ced_pair_stop.clear_pair_lost(os.getpid())  # none left: no error
    exits = []
    manager = SimpleNamespace(_subprocess_watchdog=None, _dispatch_to_scheduler=None)
    stop = TokenizerManager._stop_on_server_marker
    assert not asyncio.run(stop(manager, exit_process=exits.append))
    assert exits == []


def test_a_pair_lost_stop_answers_503_before_it_exits(monkeypatch, tmp_path):
    """A2: after a scheduler death the tokenizer workers, which have no
    schedulers to wait for, exited at once on the marker, so /health went from
    200 to no answer and never to 503. The stop keeps the process up for the
    hold (gracefully_exit already makes /health answer 503), and no longer."""
    import asyncio
    import os
    import time
    from types import SimpleNamespace

    from sglang.srt.disaggregation import ced_pair_stop
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    monkeypatch.setattr(ced_pair_stop, "_marker_dir", lambda: str(tmp_path))
    ced_pair_stop.mark_pair_lost(os.getpid(), "scheduler TP0 raised")
    manager = SimpleNamespace(
        _subprocess_watchdog=None, _dispatch_to_scheduler=lambda req: None
    )
    exits = []
    start = time.monotonic()
    asyncio.run(
        TokenizerManager._stop_on_server_marker(
            manager, wait_s=1.0, health_hold_s=0.4, exit_process=exits.append
        )
    )
    elapsed = time.monotonic() - start
    assert exits == [ced_pair_stop.EXIT_PAIR_LOST]
    assert 0.4 <= elapsed < 1.4, elapsed


def test_a_tokenizer_worker_exits_only_when_its_supervisor_stops_it(
    monkeypatch, tmp_path
):
    """A2/decdeath: worker /health had a gap between two 503 stretches. A
    uvicorn tokenizer worker (the marker is its parent's) that exits by itself
    may be restarted by its supervisor; it now exits when the supervisor's
    SIGTERM arrives, bounded, and not before the 503 hold."""
    import asyncio
    import os
    import time
    from types import SimpleNamespace

    from sglang.srt.disaggregation import ced_pair_stop
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    monkeypatch.setattr(ced_pair_stop, "_marker_dir", lambda: str(tmp_path))
    ced_pair_stop.mark_pair_lost(os.getppid(), "scheduler_1 (pid=7) exited with 143")
    manager = SimpleNamespace(
        _subprocess_watchdog=None,
        _dispatch_to_scheduler=lambda req: None,
        sigterm_received=False,
    )
    exits = []

    async def stop_then_sigterm():
        task = asyncio.ensure_future(
            TokenizerManager._stop_on_server_marker(
                manager,
                wait_s=1.0,
                health_hold_s=0.1,
                supervisor_wait_s=10.0,
                exit_process=exits.append,
            )
        )
        await asyncio.sleep(0.5)
        assert exits == []  # still serving 503 while the supervisor runs
        manager.sigterm_received = True
        await task

    start = time.monotonic()
    asyncio.run(stop_then_sigterm())
    assert exits == [ced_pair_stop.EXIT_PAIR_LOST]
    assert time.monotonic() - start < 2.0


def test_a_dead_scheduler_fails_health_and_stops_the_server_nonzero(
    monkeypatch, tmp_path
):
    """A1: both decode schedulers died and the server (uvicorn with tokenizer
    workers) kept answering /health until the launcher's SIGTERM, then exited 0.
    With a stop marker under the server (or the worker's parent), the tokenizer
    fails /health within half a second and stops without a drain, and the
    server's exit code is nonzero even when an orderly stop ends its loop."""
    import asyncio
    import os
    from types import SimpleNamespace

    from sglang.srt.disaggregation import ced_pair_stop
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    monkeypatch.setattr(ced_pair_stop, "_marker_dir", lambda: str(tmp_path))
    stops = []

    async def stop():
        stops.append(manager.gracefully_exit)
        return True

    manager = SimpleNamespace(gracefully_exit=False, _stop_on_server_marker=stop)
    ced_pair_stop.mark_pair_lost(os.getppid(), "scheduler_1 (pid=7) exited with 1")
    asyncio.run(asyncio.wait_for(TokenizerManager.sigterm_watchdog(manager), timeout=5))
    assert stops == [True]

    # The server's own exit: launch_server returns normally after the uvicorn
    # supervisor's orderly stop; the atexit hook turns that into a failure.
    exits = []
    ced_pair_stop.exit_nonzero_after_a_stop(exit_process=exits.append)
    assert exits == []
    ced_pair_stop.mark_pair_lost(os.getpid(), "scheduler TP0 raised")
    ced_pair_stop.exit_nonzero_after_a_stop(exit_process=exits.append)
    assert exits == [ced_pair_stop.EXIT_PAIR_LOST]


def test_the_subprocess_watchdog_stops_a_uvicorn_supervisor(monkeypatch, tmp_path):
    """Uvicorn's multi-worker supervisor queues SIGQUIT and has no handler for
    it: a dead child also leaves the stop marker and SIGTERMs the server, which
    the supervisor does act on. Without uvicorn, SIGQUIT alone as before."""
    import os
    import signal
    from types import SimpleNamespace

    from sglang.srt.disaggregation import ced_pair_stop
    from sglang.srt.utils import watchdog

    monkeypatch.setattr(ced_pair_stop, "_marker_dir", lambda: str(tmp_path))
    monkeypatch.setattr(watchdog, "_arm_fatal_exit", lambda: None)
    sent = []
    monkeypatch.setattr(watchdog.os, "kill", lambda pid, sig: sent.append(sig))
    dead = SimpleNamespace(is_alive=lambda: False, exitcode=1, pid=7)

    def queued_by_uvicorn(sig, frame):
        pass

    queued_by_uvicorn.__module__ = "uvicorn.supervisors.multiprocess"
    previous = signal.getsignal(signal.SIGQUIT)
    try:
        for handler, expected in (
            (signal.SIG_DFL, [signal.SIGQUIT]),
            (queued_by_uvicorn, [signal.SIGQUIT, signal.SIGTERM]),
        ):
            signal.signal(signal.SIGQUIT, handler)
            sent.clear()
            dog = watchdog.SubprocessWatchdog([dead], ["scheduler_1"])
            assert dog._check_processes()
            assert sent == expected
    finally:
        signal.signal(signal.SIGQUIT, previous)
    assert "scheduler_1 (pid=7) exited with 1" in ced_pair_stop.read_pair_lost(
        os.getpid()
    )


def test_the_decode_fail_hook_raises_while_its_file_exists(monkeypatch, tmp_path):
    from sglang.srt.disaggregation import ced_pair_stop

    now = [100.0]
    monkeypatch.setenv("SGLANG_TEST_DECODE_FAIL_DIR", str(tmp_path))
    hook = ced_pair_stop.DecodeFailHook(tp_rank=1, clock=lambda: now[0])
    hook.check()
    (tmp_path / "decode-fail.tp0").write_text("")
    now[0] += 2
    hook.check()  # another rank's file
    (tmp_path / "decode-fail.tp1").write_text("")
    now[0] += 0.5
    hook.check()  # checked at most once a second
    now[0] += 1
    with pytest.raises(RuntimeError, match="TP1"):
        hook.check()

    monkeypatch.delenv("SGLANG_TEST_DECODE_FAIL_DIR")
    ced_pair_stop.DecodeFailHook(tp_rank=1).check()


def test_no_failure_marker_during_an_orderly_stop(monkeypatch, tmp_path):
    """A rank that fails because its TP peer already left in an orderly stop
    must not turn that stop into exit 3; a failure marked before the orderly
    stop still exits 3."""
    from sglang.srt.disaggregation import ced_pair_stop

    monkeypatch.setattr(ced_pair_stop, "_marker_dir", lambda: str(tmp_path))
    pid = os.getpid()
    ced_pair_stop.mark_orderly_stop(pid)
    ced_pair_stop.mark_pair_lost(pid, "scheduler TP1 raised after TP0 left")
    assert ced_pair_stop.read_pair_lost(pid) is None
    exits = []
    ced_pair_stop.exit_nonzero_after_a_stop(exit_process=exits.append)
    assert exits == []

    ced_pair_stop.clear_pair_lost(pid)
    ced_pair_stop.mark_pair_lost(pid, "decode TP1 exited with 1")
    ced_pair_stop.mark_orderly_stop(pid)
    ced_pair_stop.exit_nonzero_after_a_stop(exit_process=exits.append)
    assert exits == [ced_pair_stop.EXIT_PAIR_LOST]
