"""Publish numeric scheduler progress for a local pair supervisor.

No prompts, request IDs, tensors, exception text or local variables leave this
module. A heartbeat comes from the scheduler thread, never an independent
timer that could keep a stalled scheduler looking healthy.
"""

from array import array
from collections import deque
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import time


_reporter = None
_stack_stream = None
_sample_stream = None
STAGES = {"recv_requests": 1, "process_input_requests": 2,
          "get_next_batch_to_run": 3, "run_batch": 4,
          "process_batch_result": 5, "sanity_check_cache": 6,
          "idle": 7, "process_queue": 8}
STALL_TRACKED_STAGES = {
    "process_input_requests",
    "get_next_batch_to_run",
    "run_batch",
    "process_batch_result",
    "process_queue",
}


def _scheduler_snapshot(directory, role, rank):
    reporter = _reporter
    scheduler = getattr(reporter, "scheduler", None)
    if reporter is None or scheduler is None:
        _send_diagnostic(directory, {"event": "scheduler_snapshot_unavailable", "role": role,
                                     "rank": rank, "code": 1})
        return
    record = {"event": "scheduler_snapshot", "role": role, "rank": rank,
              "stage_code": reporter.stages[-1] if reporter.stages else 0,
              "last_step_ms": reporter.last_step_ms}
    if reporter.depth:
        record["step_age_ms"] = max(0, int((reporter.clock() - reporter.stage_started) * 1000))
    batch = getattr(scheduler, "cur_batch", None)
    if batch is None:
        batch = getattr(scheduler, "cur_batch_for_debug", None)
    if batch is None:
        batch = getattr(scheduler, "running_batch", None)
    requests = getattr(batch, "reqs", None)
    if type(requests) is list and len(requests) <= 65536:
        requests = tuple(requests)
        record["batch_size"] = len(requests)
        for attribute, field in (("origin_input_ids", "input_tokens"), ("output_ids", "output_tokens")):
            values = [getattr(request, attribute, None) for request in requests]
            if all(type(value) in (list, array) for value in values):
                record[field] = sum(len(value) for value in values)
    _send_diagnostic(directory, record)


def _diagnostic_requests(streams, directory, role, rank):
    import select

    active = [s for s in streams if s is not None]
    while active:
        try:
            readable, _, _ = select.select(active, [], [], 1)
            if not readable:
                continue
        except (OSError, ValueError):
            return
        for sock in readable:
            try:
                command = sock.recv(1)
            except (OSError, ValueError):
                command = b""
            if not command:
                active.remove(sock)
                continue
            if command not in (b"N", b"S"):
                continue
            try:
                _scheduler_snapshot(directory, role, rank)
            except Exception:
                _send_diagnostic(directory, {"event": "scheduler_snapshot_unavailable", "role": role,
                                             "rank": rank, "code": 2})
            if command == b"S":
                continue
            try:
                import torch
                from sglang.srt.utils.pair_nccl_diagnostics import project_trace

                raw = torch._C._distributed_c10d._dump_nccl_trace_json(True, False)
                records, rejected = project_trace(raw)
                del raw
                sent = 0
                for record in reversed(records):
                    # Preserve the newest operation first if a damaged receiver
                    # cannot accept the complete bounded snapshot.
                    sent += bool(_send_diagnostic(directory, {"event": "nccl_collective", "role": role,
                                                              "rank": rank, **record}))
                _send_diagnostic(directory, {"event": "nccl_snapshot", "role": role,
                                             "rank": rank, "count": sent,
                                             "rejected": rejected + len(records) - sent})
            except Exception:
                _send_diagnostic(directory, {"event": "nccl_snapshot_unavailable", "role": role,
                                             "rank": rank, "code": 2})


def _send_diagnostic(directory, record):
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
            # Snapshot traffic comes from the diagnostic thread only. A short
            # connected-socket wait handles the receiver's small datagram queue.
            # At most 34 records bound this wait to 680ms per rank. Error events
            # in the scheduler/watchdog remain nonblocking below.
            sender.settimeout(0.02)
            sender.connect(str(Path(directory) / "events.sock"))
            sender.send(json.dumps(record).encode())
        return True
    except OSError:
        return False


def error_event(event, *, rank=None, code=None, count=None, bytes_count=None):
    role = os.environ.get("SGLANG_PAIR_ROLE")
    directory = os.environ.get("SGLANG_PAIR_RUN_DIR")
    allowed = {"rank_failed", "watchdog_timeout", "communicator_abort_timeout", "cuda_error", "nccl_error", "diagnostic_failed", "kv_transfer_failed", "communicator_abort_started", "communicator_abort_finished", "communicator_abort_failed", "fatal_exit_deadline", "gpu_event_query_failed"}
    if role not in {"prefill", "decode"} or not directory or event not in allowed:
        return
    if rank is None and _reporter is not None:
        rank = _reporter.rank
    value = {"event": event, "role": role}
    for key, number in (("rank", rank), ("code", code), ("count", count), ("bytes", bytes_count)):
        if number is not None:
            if type(number) is not int or not -(2**63) < number < 2**63:
                return
            value[key] = number
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
            sender.setblocking(False)
            sender.sendto(json.dumps(value).encode(), str(Path(directory) / "events.sock"))
    except OSError:
        pass  # Diagnostics must not block or keep a failed process alive.


_KERNEL_NAME = None


def compile_event(kernel, duration_ms):
    """Report one Triton compile (not a cache hit) or one SGLang JIT module
    build (kernels/jit/utils/compile/loader.py, kernel "sgl_jit_<family>") to
    the pair supervisor.

    Only the kernel's function name in code and the compile time leave the
    process. The supervisor forwards it once this worker is ready (after its
    warmup); before that a compile is part of the startup it already times.
    Outside a pair this does nothing.
    """
    global _KERNEL_NAME
    role = os.environ.get("SGLANG_PAIR_ROLE")
    directory = os.environ.get("SGLANG_PAIR_RUN_DIR")
    if role not in {"prefill", "decode"} or not directory:
        return
    if _KERNEL_NAME is None:
        import re

        _KERNEL_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
    if type(kernel) is not str or _KERNEL_NAME.fullmatch(kernel) is None:
        return
    if type(duration_ms) is not int or not 0 <= duration_ms < 2**63:
        return
    value = {"event": "jit_compile", "role": role, "kernel": kernel, "duration_ms": duration_ms}
    if _reporter is not None:
        value["rank"] = _reporter.rank
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
            sender.setblocking(False)
            sender.sendto(json.dumps(value).encode(), str(Path(directory) / "events.sock"))
    except OSError:
        pass  # Diagnostics must not block a compile.


class Progress:
    def __init__(self, directory, role, rank, *, event_factory=None, clock=time.monotonic):
        self.path = Path(directory) / f"{role}-{rank}.json"
        self.rank = rank
        self.clock = clock
        self.event_factory = event_factory
        self.pending = deque()
        self.unobserved_since = None
        self.depth = 0
        self.stage_started = 0.0
        self.completed = 0.0
        self.last_write = 0.0
        self.last_published_state = None
        self.last_poll = float("-inf")
        self.starting = True
        self.failed = False
        self.scheduler = None
        self.stages = []
        self.last_step_ms = 0
        self.window_max_step_ms = 0
        self.step_seq = 0
        self.slow_step_count = 0
        self.slow_step_ms = int(os.environ.get("SGLANG_PAIR_SLOW_STEP_MS", "250") or "250")
        self.run_batch_depth = 0
        self.run_batch_started = 0.0
        self.last_published_run_batch_started = 0.0
        self.last_published_stage_started = 0.0
        self.publish(force=True)

    def publish(self, force=False):
        now = self.clock()
        if not force and now - self.last_write < 0.5:
            return
        pending_since = min([stamp for stamp, _ in self.pending]
                            + ([self.unobserved_since] if self.unobserved_since is not None else [])
                            + ([self.stage_started] if self.depth else []) or [0.0])
        state = "failed" if self.failed else "starting" if self.starting else "busy" if pending_since else "idle"
        if state == "idle":
            self.last_step_ms = 0
            self.window_max_step_ms = 0
        max_step_ms = max(self.last_step_ms, self.window_max_step_ms)
        stage_started = self.stage_started if self.depth else 0.0
        record = {"pid": os.getpid(), "state": state, "updated": now,
                  "completed": self.completed, "pending_since": pending_since,
                  "step_seq": self.step_seq, "slow_step_count": self.slow_step_count,
                  "last_step_ms": self.last_step_ms, "max_step_ms": max_step_ms,
                  "run_batch_started": self.run_batch_started,
                  "stage_started": stage_started}
        temporary = self.path.with_suffix(f".{os.getpid()}.tmp")
        try:
            temporary.write_text(json.dumps(record))
            temporary.replace(self.path)
            self.last_write = now
            self.last_published_state = state
            self.last_published_run_batch_started = self.run_batch_started
            self.last_published_stage_started = stage_started
            self.window_max_step_ms = 0
        except OSError:
            # The external supervisor treats absent/stale progress as failure.
            error_event("diagnostic_failed", rank=self.rank)

    def poll(self):
        now = self.clock()
        if now - self.last_poll < 0.1:
            return
        self.last_poll = now
        try:
            if self.unobserved_since is not None:
                # One marker covers all work submitted since the last marker.
                # Idle polling also records a marker, so the final batch cannot
                # disappear from progress tracking when no later batch arrives.
                self.pending.append((self.unobserved_since, self.event_factory()))
                self.unobserved_since = None
            while self.pending and self.pending[0][1].query():
                self.pending.popleft()
                self.completed = self.clock()
        except Exception:
            self.failed = True
            error_event("gpu_event_query_failed", rank=self.rank)
            self.publish(force=True)
            raise

    @contextmanager
    def stage(self, name):
        self.poll()
        if not self.depth:
            self.stage_started = self.clock()
        if name == "run_batch":
            if self.run_batch_depth == 0:
                self.run_batch_started = self.clock()
            self.run_batch_depth += 1
        self.depth += 1
        self.stages.append(STAGES.get(name, 0))
        # Publish entry into busy work (or a tracked stage when the last
        # published start timestamp was 0.0) before it can block. Once
        # published, the regular heartbeat preserves progress without per-step I/O.
        force_run_batch = name == "run_batch" and (
            self.last_published_state != "busy" or self.last_published_run_batch_started == 0.0
        )
        force_stage = (
            name in STALL_TRACKED_STAGES
            and self.last_published_state == "busy"
            and self.last_published_stage_started == 0.0
        )
        self.publish(force=force_run_batch or force_stage)
        try:
            yield
            if name == "run_batch":
                # Track every batch immediately. CUDA marker creation and
                # queries run at most every 100ms, including during idle loops.
                if self.unobserved_since is None:
                    self.unobserved_since = self.stage_started
        except BaseException:
            self.failed = True
            error_event("rank_failed", rank=self.rank)
            raise
        finally:
            if name == "run_batch":
                self.run_batch_depth -= 1
                if self.run_batch_depth == 0:
                    elapsed_ms = max(0, int((self.clock() - self.run_batch_started) * 1000))
                    self.last_step_ms = elapsed_ms
                    if elapsed_ms > self.window_max_step_ms:
                        self.window_max_step_ms = elapsed_ms
                    if self.slow_step_ms > 0 and elapsed_ms >= self.slow_step_ms:
                        self.slow_step_count += 1
                    self.step_seq += 1
                    self.run_batch_started = 0.0
            self.depth -= 1
            if not self.depth:
                self.stage_started = 0.0
            self.stages.pop()
            self.poll()
            self.publish(force=self.failed)

    def ready(self):
        self.starting = False
        self.publish(force=True)


def initialize(rank):
    global _reporter, _stack_stream, _sample_stream
    directory = os.environ.get("SGLANG_PAIR_RUN_DIR")
    role = os.environ.get("SGLANG_PAIR_ROLE")
    if directory and role in {"prefill", "decode"}:
        # Set by the pair supervisor: the ranks of this role's earlier workers
        # in the pair, so two prefill workers never share a rank.
        rank += int(os.environ.get("SGLANG_PAIR_RANK_BASE", "0"))
        _reporter = Progress(directory, role, rank)
        # Raw stack bytes go only to the local supervisor's memory. Its parser
        # exports approved code locations. No traceback file is created.
        stream = None
        registered = False
        try:
            import faulthandler
            import signal

            stream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            stream.settimeout(0.2)
            stream.connect(str(Path(directory) / "stacks.sock"))
            stream.sendall(json.dumps({"role": role, "rank": rank}).encode() + b"\n")
            faulthandler.register(signal.SIGUSR2, file=stream.fileno(), all_threads=True)
            registered = True
            stream.sendall(b"ready\n")
            stream.setblocking(False)
            _stack_stream = stream
        except (OSError, RuntimeError, ValueError):
            if registered:
                faulthandler.unregister(signal.SIGUSR2)
            if stream is not None:
                stream.close()
                stream = None
            error_event("diagnostic_failed", rank=rank)
        # Dedicated non-fatal sample channel so delayed sample bytes and sample
        # commands can never share a kernel buffer with fatal SIGUSR2 captures.
        sample_stream = None
        sample_registered = False
        sample_signal = getattr(signal, "SIGRTMIN", None) if "signal" in locals() else None
        if sample_signal is not None:
            sample_signal += 1
            try:
                sample_stream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sample_stream.settimeout(0.2)
                sample_stream.connect(str(Path(directory) / "stacks.sock"))
                sample_stream.sendall(
                    json.dumps({"role": role, "rank": rank, "channel": "sample"}).encode() + b"\n"
                )
                faulthandler.register(sample_signal, file=sample_stream.fileno(), all_threads=True)
                sample_registered = True
                sample_stream.sendall(b"ready\n")
                sample_stream.setblocking(False)
                _sample_stream = sample_stream
            except (OSError, RuntimeError, ValueError):
                if sample_registered:
                    faulthandler.unregister(sample_signal)
                if sample_stream is not None:
                    sample_stream.close()
                    sample_stream = None
        if stream is not None or sample_stream is not None:
            import threading
            threading.Thread(target=_diagnostic_requests,
                             args=([stream, sample_stream], directory, role, rank), daemon=True).start()


def scheduler_ready(scheduler):
    if _reporter is None:
        return
    import torch

    def completion_event():
        event = torch.cuda.Event()
        event.record(scheduler.forward_stream)
        return event

    _reporter.event_factory = completion_event
    _reporter.scheduler = scheduler
    _reporter.ready()


@contextmanager
def stage(name):
    if _reporter is None or _reporter.starting:
        yield
    else:
        with _reporter.stage(name):
            yield
