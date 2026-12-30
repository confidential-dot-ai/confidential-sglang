"""Bounded code-only stack snapshots. Raw stack text stays in RAM.

The worker writes faulthandler output to a private socket. The supervisor
exports only installed, root-owned Python file labels and line numbers.
Function names, thread addresses, local values and unknown paths are dropped.
"""
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import select
import signal
import socket
import stat
import struct
import threading
import time

ROOTS = (("/opt/sglang/python/sglang", "sglang"),
         ("/opt/dsv41/lib/python3.12/site-packages/torch", "torch"),
         ("/opt/dsv41/lib/python3.12/site-packages/uvicorn", "uvicorn"),
         ("/opt/dsv41/lib/python3.12/site-packages/zmq", "zmq"),
         ("/usr/lib/python3.12", "python"))
FRAME = re.compile(r'  File "([^"\r\n]+)", line ([0-9]+) in [^\r\n]*')
HEADER = re.compile(r'(Current thread|Thread) 0x[0-9a-fA-F]+.*:')
SNAPSHOT_SECONDS = 1.5
MAX_CAPTURE_BYTES = 262144
SAMPLE_SIGNAL = signal.SIGRTMIN + 1 if hasattr(signal, "SIGRTMIN") else None
SCHEDULER_LOCATION_PREFIXES = (
    "sglang/srt/managers/scheduler.py",
    "sglang/srt/disaggregation/decode.py",
    "sglang/srt/disaggregation/prefill.py",
    "sglang/srt/speculative/",
    "sglang/srt/layers/engram_cpu_staging.py",
    "sglang/srt/constrained/",
)


def code_catalog():
    result = {}
    for directory, label in ROOTS:
        root = Path(directory)
        if not root.is_dir():
            continue
        for path in root.rglob("*.py"):
            try:
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022:
                    continue
                result[str(path)] = label + "/" + path.relative_to(root).as_posix()
            except OSError:
                continue
    return result


class StackSnapshots:
    def __init__(self, directory, ranks, emit, catalog=None):
        self.directory = Path(directory)
        self.ranks = set(ranks)
        self.emit = emit
        self.catalog = code_catalog() if catalog is None else dict(catalog)
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.peers = {}
        self.sample_peers = {}
        self.frames = defaultdict(list)      # keyed by ((channel, generation), (role, rank))
        self.rejected = defaultdict(int)     # keyed by ((channel, generation), (role, rank))
        self.requested = False
        self.sample_active = False
        self.fatal_generation = 0
        self.sample_generation = 0
        self.burst_active = False
        self.last_sample_by_role = {}
        self.trace_acks = set()
        self.readers = threading.BoundedSemaphore(max(1, len(self.ranks) * 4))
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(str(self.directory / "stacks.sock"))
        os.chmod(self.directory / "stacks.sock", 0o600)
        self.server.listen(max(8, len(self.ranks) * 4))
        self.server.settimeout(0.1)
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while not self.stop.is_set():
            try:
                connection, _ = self.server.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            if not self.readers.acquire(blocking=False):
                connection.close()
                continue
            threading.Thread(target=self._read, args=(connection,), daemon=True).start()

    def _read(self, connection):
        key = None
        channel = "fatal"
        try:
            connection.settimeout(0.1)
            pid, uid, _ = struct.unpack("3i", connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
            if uid != os.getuid():
                return
            header = bytearray()
            deadline = time.monotonic() + 2
            while b"\n" not in header and len(header) <= 256 and time.monotonic() < deadline:
                try:
                    data = connection.recv(1)
                except socket.timeout:
                    continue
                if not data:
                    return
                header.extend(data)
            hello = json.loads(header)
            if type(hello) is not dict or set(hello) not in ({"role", "rank"}, {"role", "rank", "channel"}):
                return
            if type(hello["role"]) is not str or type(hello["rank"]) is not int:
                return
            channel = hello.get("channel", "fatal")
            if channel not in {"fatal", "sample"}:
                return
            key = (hello["role"], hello["rank"])
            if key not in self.ranks:
                return
            path = self.directory / f"{key[0]}-{key[1]}.json"
            if path.stat().st_size > 1024 or json.loads(path.read_text()).get("pid") != pid:
                return
            ready = bytearray()
            while b"\n" not in ready and len(ready) < 16 and time.monotonic() < deadline:
                try:
                    data = connection.recv(1)
                except socket.timeout:
                    continue
                if not data:
                    return
                ready.extend(data)
            if ready != b"ready\n":
                return
            peer_map = self.peers if channel == "fatal" else self.sample_peers
            with self.lock:
                if key in peer_map:
                    return
                peer_map[key] = (pid, connection)
            buffer = bytearray()
            total = 0
            thread = -1
            current = False
            seen_generation = None
            while not self.stop.is_set():
                try:
                    data = connection.recv(4096)
                except socket.timeout:
                    continue
                if not data:
                    break
                with self.lock:
                    if channel == "fatal":
                        active = self.requested
                        gen = ("fatal", self.fatal_generation)
                    else:
                        active = self.sample_active and not self.requested
                        gen = ("sample", self.sample_generation)
                if not active:
                    buffer.clear()
                    continue
                if gen != seen_generation:
                    # Reset per-capture parser state so repeated samples never
                    # exhaust the 256 KiB cap or carry partial lines across captures.
                    buffer.clear()
                    total = 0
                    thread = -1
                    current = False
                    seen_generation = gen
                total += len(data)
                if total > MAX_CAPTURE_BYTES:
                    with self.lock:
                        cur = ("fatal", self.fatal_generation) if channel == "fatal" else ("sample", self.sample_generation)
                        if cur == gen and (channel == "fatal" or not self.requested):
                            self.rejected[(gen, key)] += 1
                    continue
                buffer.extend(data)
                while b"\n" in buffer:
                    raw, _, remainder = buffer.partition(b"\n")
                    buffer = bytearray(remainder)
                    if len(raw) > 2048:
                        with self.lock:
                            cur = ("fatal", self.fatal_generation) if channel == "fatal" else ("sample", self.sample_generation)
                            if cur == gen and (channel == "fatal" or not self.requested):
                                self.rejected[(gen, key)] += 1
                        continue
                    line = raw.decode("utf-8", errors="replace")
                    match = HEADER.fullmatch(line)
                    if match:
                        thread += 1
                        current = match[1] == "Current thread"
                        continue
                    match = FRAME.fullmatch(line)
                    if match is None:
                        continue
                    location = self.catalog.get(os.path.normpath(match[1]))
                    number = int(match[2]) if len(match[2]) <= 7 else 0
                    if location is None or not 1 <= number <= 1000000 or thread < 0:
                        with self.lock:
                            cur = ("fatal", self.fatal_generation) if channel == "fatal" else ("sample", self.sample_generation)
                            if cur == gen and (channel == "fatal" or not self.requested):
                                self.rejected[(gen, key)] += 1
                        continue
                    with self.lock:
                        cur = ("fatal", self.fatal_generation) if channel == "fatal" else ("sample", self.sample_generation)
                        if cur == gen and (channel == "fatal" or not self.requested):
                            bucket = self.frames[(gen, key)]
                            if len(bucket) < 2048:
                                bucket.append((current, thread, location, number))
                            else:
                                self.rejected[(gen, key)] += 1
                if len(buffer) > 2048:
                    buffer.clear()
                    with self.lock:
                        cur = ("fatal", self.fatal_generation) if channel == "fatal" else ("sample", self.sample_generation)
                        if cur == gen and (channel == "fatal" or not self.requested):
                            self.rejected[(gen, key)] += 1
        except (OSError, ValueError, TypeError, KeyError):
            pass  # Never format input, peer data or exception text.
        finally:
            if key is not None:
                peer_map = self.peers if channel == "fatal" else self.sample_peers
                with self.lock:
                    if peer_map.get(key, (None, None))[1] is connection:
                        del peer_map[key]
            connection.close()
            self.readers.release()

    def _emit(self, *args, **kwargs):
        try:
            self.emit(*args, **kwargs)
        except Exception:
            pass  # A log sink failure must not produce a raw traceback.

    @staticmethod
    def _send_nonblocking(connection, payload):
        """Send without waiting on CPython's socket timeout if the send buffer is full."""
        try:
            _, writable, _ = select.select([], [connection], [], 0)
            if writable:
                connection.send(payload, socket.MSG_DONTWAIT)
        except (OSError, ValueError):
            pass

    def request(self, known_pids):
        with self.lock:
            if self.requested:
                return
            # Atomically supersede any active non-fatal sample. Fatal captures
            # use their own dedicated socket/signal channel (SIGUSR2), so
            # delayed sample bytes can never contaminate fatal frames.
            self.requested = True
            self.sample_active = False
            self.fatal_generation += 1
            gen = ("fatal", self.fatal_generation)
            self.trace_acks.clear()
            peers = dict(self.peers)
        for key in sorted(self.ranks):
            peer = peers.get(key)
            if peer is None or known_pids.get(key) != peer[0]:
                continue
            try:
                os.kill(peer[0], signal.SIGUSR2)
            except OSError:
                pass
            self._send_nonblocking(peer[1], b"N")
        threading.Thread(target=self._finish, args=(gen, sorted(self.ranks), True, SNAPSHOT_SECONDS), daemon=True).start()

    def _start_sample_capture(self, known_pids, ranks, *, require_peer=False):
        if SAMPLE_SIGNAL is None:
            return None
        with self.lock:
            if self.requested or self.sample_active:
                return None
            sample_peers = dict(self.sample_peers)
            matched = [
                (key, sample_peers[key]) for key in ranks
                if key in sample_peers and known_pids.get(key) == sample_peers[key][0]
            ]
            if require_peer and not matched:
                return None
            self.sample_active = True
            self.sample_generation += 1
            gen = ("sample", self.sample_generation)
        for _, sample_peer in matched:
            try:
                os.kill(sample_peer[0], SAMPLE_SIGNAL)
            except OSError:
                pass
            self._send_nonblocking(sample_peer[1], b"S")
        return gen

    def request_sample(self, known_pids, *, target_roles=None, cooldown_seconds=300.0, now=None, require_peer=False):
        """Non-fatal, rate-limited stack + scheduler snapshot for slow-step diagnosis.

        Uses the dedicated sample socket/signal channel and does not set
        self.requested, so a later fatal request() atomically supersedes any
        active sample without blocking or risking cross-channel contamination.
        """
        if SAMPLE_SIGNAL is None:
            return False
        current = time.monotonic() if now is None else now
        ranks = [key for key in sorted(self.ranks) if target_roles is None or key[0] in target_roles]
        if not ranks:
            return False
        roles = sorted({key[0] for key in ranks})
        with self.lock:
            if (
                self.requested
                or self.sample_active
                or self.burst_active
                or any(current - self.last_sample_by_role.get(role, float("-inf")) < cooldown_seconds for role in roles)
            ):
                return False
            sample_peers = dict(self.sample_peers)
            matched = [
                (key, sample_peers[key]) for key in ranks
                if key in sample_peers and known_pids.get(key) == sample_peers[key][0]
            ]
            if require_peer and not matched:
                return False
            self.sample_active = True
            for role in roles:
                self.last_sample_by_role[role] = current
            self.sample_generation += 1
            gen = ("sample", self.sample_generation)
        for _, sample_peer in matched:
            try:
                os.kill(sample_peer[0], SAMPLE_SIGNAL)
            except OSError:
                pass
            self._send_nonblocking(sample_peer[1], b"S")
        threading.Thread(target=self._finish, args=(gen, ranks, False), daemon=True).start()
        return True

    def request_burst(self, known_pids, *, target_roles=None, samples=5, interval_seconds=0.6,
                      cooldown_seconds=300.0, now=None, require_peer=True):
        """Trigger a bounded burst of non-fatal stack samples on a cooldown."""
        if SAMPLE_SIGNAL is None:
            return False
        current = time.monotonic() if now is None else now
        ranks = [key for key in sorted(self.ranks) if target_roles is None or key[0] in target_roles]
        if not ranks or samples < 1:
            return False
        roles = sorted({key[0] for key in ranks})
        with self.lock:
            if (
                self.requested
                or self.sample_active
                or self.burst_active
                or any(current - self.last_sample_by_role.get(role, float("-inf")) < cooldown_seconds for role in roles)
            ):
                return False
            if require_peer and not any(
                key in self.sample_peers and known_pids.get(key) == self.sample_peers[key][0] for key in ranks
            ):
                return False
            self.burst_active = True
            for role in roles:
                self.last_sample_by_role[role] = current
        pids_snapshot = dict(known_pids)

        def run_burst():
            try:
                for i in range(samples):
                    if self.stop.is_set() or self.requested:
                        return
                    gen = self._start_sample_capture(pids_snapshot, ranks, require_peer=require_peer)
                    if gen is None:
                        return
                    self._finish(gen, ranks, False, capture_seconds=0.4)
                    if i + 1 < samples and self.stop.wait(interval_seconds):
                        return
            finally:
                with self.lock:
                    self.burst_active = False

        threading.Thread(target=run_burst, daemon=True).start()
        return True

    def acknowledge(self, role, rank):
        if type(role) is str and type(rank) is int and (role, rank) in self.ranks:
            with self.lock:
                self.trace_acks.add((role, rank))

    @staticmethod
    def _prioritize_frames(rows):
        by_thread = defaultdict(list)
        for row in rows:
            by_thread[row[1]].append(row)

        def thread_priority(item):
            tid, t_rows = item
            is_sched = any(loc.startswith(SCHEDULER_LOCATION_PREFIXES) for _, _, loc, _ in t_rows)
            is_cur = any(cur for cur, _, _, _ in t_rows)
            return (0 if is_sched else 1, 0 if is_cur else 1, tid)

        ordered = []
        for _, t_rows in sorted(by_thread.items(), key=thread_priority):
            ordered.extend(t_rows)
        return ordered

    def _finish(self, gen, target_ranks=None, expect_nccl=True, capture_seconds=SNAPSHOT_SECONDS):
        # Do not make shutdown depend on a worker or on CUDA/NCCL cleanup.
        time.sleep(capture_seconds)
        ranks = sorted(self.ranks) if target_ranks is None else target_ranks
        with self.lock:
            if expect_nccl:
                superseded = False
            else:
                superseded = self.requested or ("sample", self.sample_generation) != gen
                if not superseded:
                    self.sample_active = False
            frames = {key: list(self.frames.pop((gen, key), ())) for key in ranks}
            rejected = {key: self.rejected.pop((gen, key), 0) for key in ranks}
            trace_acks = set(self.trace_acks)
        if superseded and not expect_nccl:
            # A fatal request superseded this non-fatal sample; drop silently.
            return
        for role, rank in ranks:
            rows = self._prioritize_frames(frames.get((role, rank), []))
            for index, (_, thread, location, line) in enumerate(rows[:128]):
                self._emit("stack_frame", role, rank=rank, thread=thread, frame=index,
                          location=location, line=line)
            self._emit("stack_dump_complete" if rows else "stack_dump_unavailable", role,
                      rank=rank, count=min(len(rows), 128),
                      rejected=rejected.get((role, rank), 0) + max(0, len(rows) - 128))
            if expect_nccl and (role, rank) not in trace_acks:
                self._emit("nccl_snapshot_unavailable", role, rank=rank, code=1)

    def close(self):
        self.stop.set()
        self.server.close()
        with self.lock:
            for peer_map in (self.peers, self.sample_peers):
                for _, connection in peer_map.values():
                    try:
                        connection.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass


def verify_catalog():
    """Fail the image build if critical public code cannot enter a snapshot."""
    required = {
        'sglang/srt/managers/scheduler.py',
        'sglang/srt/disaggregation/decode.py',
        'sglang/srt/disaggregation/prefill.py',
        'sglang/srt/layers/engram_staging.py',
        'sglang/srt/layers/engram_cpu_staging.py',
        'sglang/srt/speculative/spec_utils.py',
        'sglang/srt/constrained/xgrammar_backend.py',
        'sglang/srt/distributed/parallel_state.py',
        'sglang/srt/distributed/device_communicators/pynccl_wrapper.py',
        'torch/distributed/distributed_c10d.py',
    }
    if not required <= set(code_catalog().values()):
        raise RuntimeError('required diagnostic code locations are missing')


if __name__ == '__main__':
    verify_catalog()
