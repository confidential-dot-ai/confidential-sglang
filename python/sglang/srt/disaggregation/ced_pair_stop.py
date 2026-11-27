"""How a PD worker stops when one of its ranks is lost, bounded to a few
seconds and without SIGKILL.

A scheduler whose event loop raised, a scheduler SIGTERMed while its server
still serves, and a scheduler or detokenizer the server's subprocess watchdog
finds dead leave a marker for their server process. The server's /health then
fails within half a second, its tokenizer stops without a drain (the requests
cannot finish), waits for the schedulers to exit by themselves (never SIGKILLs
them: SIGKILL of a process holding a GPU context has left these VMs' driver in
NV_ERR_NO_MEMORY), and the server exits with EXIT_PAIR_LOST, also when an
orderly SIGTERM stops it first, so supervisors that restart on failure do. The
DSV4.1 launcher tears the pair down on the marker.

The server's own orderly stop (kill_process_tree SIGTERMing its GPU children)
leaves an orderly-stop marker first: a scheduler SIGTERMed then is not a
failure, and a deliberate stop exits 0.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from typing import Callable, Optional

logger = logging.getLogger(__name__)

# Nonzero: a pair-lost stop is a failure to restart, not a clean shutdown.
EXIT_PAIR_LOST = 3
# Arbitrary: how long the GPU work in flight gets before the process exits.
QUIESCE_S = 1.0


def _marker_dir() -> str:
    return "/dev/shm" if os.path.isdir("/dev/shm") else "/tmp"


def marker_path(server_pid: int) -> str:
    return os.path.join(_marker_dir(), f"sglang-ced-pair-lost-{server_pid}")


def mark_pair_lost(server_pid: int, reason: str) -> None:
    """Leave the server's failure marker, unless the server is in an orderly
    stop: a child or rank that goes then (SIGTERMed, or failing because a peer
    already left) is part of that stop, which exits 0."""
    if orderly_stop(server_pid):
        logger.info("Server %d is stopping in order; not a failure: %s", server_pid, reason)
        return
    try:
        with open(marker_path(server_pid), "w") as f:
            f.write(reason[:2000] + "\n")
    except OSError:
        logger.exception("CED pair lost: could not leave the marker")


def read_pair_lost(server_pid: int) -> Optional[str]:
    """The reason a scheduler left for ``server_pid``, or None (an ordinary
    SIGTERM). The marker stays: the DSV4.1 launcher watches for it, since a 503
    from /health alone can also mean a slow health check under load."""
    try:
        with open(marker_path(server_pid)) as f:
            return f.read().strip()
    except OSError:
        return None


def _orderly_path(server_pid: int) -> str:
    return os.path.join(_marker_dir(), f"sglang-orderly-stop-{server_pid}")


def mark_orderly_stop(server_pid: int) -> None:
    """The server is stopping in order (an operator's SIGTERM, a clean
    shutdown): a scheduler it SIGTERMs now is not a failure."""
    try:
        with open(_orderly_path(server_pid), "w") as f:
            f.write("orderly\n")
    except OSError:
        logger.exception("could not leave the orderly-stop marker")


def orderly_stop(server_pid: int) -> bool:
    return os.path.exists(_orderly_path(server_pid))


def read_server_stop() -> Optional[str]:
    """The marker this server process carries: its own (a single-process server)
    or its parent's (a tokenizer worker under the uvicorn supervisor)."""
    reason = read_pair_lost(os.getpid())
    return reason if reason is not None else read_pair_lost(os.getppid())


def exit_nonzero_after_a_stop(*, exit_process=os._exit) -> None:
    """atexit of a server process (registered when it starts its schedulers):
    an orderly stop after its pair was lost or a scheduler died, such as the
    uvicorn supervisor's SIGTERM path, still exits with EXIT_PAIR_LOST."""
    reason = read_pair_lost(os.getpid())
    if reason is None:
        return
    logger.error("Exiting with %d: %s", EXIT_PAIR_LOST, reason)
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    exit_process(EXIT_PAIR_LOST)


def clear_pair_lost(server_pid: int) -> None:
    """A server starting: a marker under its pid is an earlier process's (pid
    reuse) and must not read as this server's pair lost."""
    for path in (marker_path(server_pid), _orderly_path(server_pid)):
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass


class DecodeFailHook:
    """Test hook: while <SGLANG_TEST_DECODE_FAIL_DIR>/decode-fail.tp<rank>
    exists, that decode scheduler raises from its event loop, so a scheduler's
    death (server marker, /health, exit code) is tested without SIGKILL.
    Checked at most once a second; nothing when the directory is unset."""

    def __init__(self, *, tp_rank: int, clock: Callable[[], float] = time.monotonic):
        from sglang.srt.environ import envs

        out = envs.SGLANG_TEST_DECODE_FAIL_DIR.get()
        self._path = os.path.join(out, f"decode-fail.tp{tp_rank}") if out else None
        self._tp_rank = tp_rank
        self._clock = clock
        self._next_check = 0.0

    def check(self) -> None:
        if self._path is None:
            return
        now = self._clock()
        if now < self._next_check:
            return
        self._next_check = now + 1.0
        if os.path.exists(self._path):
            raise RuntimeError(
                f"decode scheduler TP{self._tp_rank}: failure requested by "
                f"{self._path} (test hook)"
            )


def quiesce_gpu(timeout_s: float = QUIESCE_S) -> bool:
    """Let the GPU work this process queued finish, for at most timeout_s (a
    thread, since a synchronize cannot be bounded otherwise). Nothing waits on
    another process on the device (host-gated rings), so it normally does."""
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return True
    done = threading.Event()

    def sync():
        try:
            torch.cuda.synchronize()
        finally:
            done.set()

    threading.Thread(target=sync, name="ced-quiesce", daemon=True).start()
    return done.wait(timeout_s)
