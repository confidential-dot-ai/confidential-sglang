#!/usr/bin/env python3
"""Run one prefill/decode pair: one decode and one or more prefill workers.
Emit only fixed, reviewed error records.

The workers keep separate HTTP/metrics ports. Their raw stdout and stderr
are discarded, including native-library output. Reviewed events arrive on a
local datagram socket and pass a strict schema before reaching container logs.
The status handler reads cached state only; it never calls CUDA or a worker.
"""

from __future__ import annotations

import argparse
import ctypes
import http.client
import json
import math
import os
from pathlib import Path
import resource
import secrets
import re
import signal
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pair_diagnostics import SNAPSHOT_SECONDS, StackSnapshots
from private_log_sink import LogSink, NonblockingStdout


ROLES = {"prefill", "decode"}
EVENTS = {
    "rank_failed", "watchdog_timeout", "communicator_abort_timeout",
    "child_exit", "progress_stale", "startup_timeout", "shutdown_timeout",
    "supervisor_failed", "cuda_error", "nccl_error", "diagnostic_failed",
    "kv_transfer_failed",
    "status_request_failed", "rank_progress_failed",
    "stack_frame", "stack_dump_complete", "stack_dump_unavailable",
    "communicator_abort_started", "communicator_abort_finished",
    "communicator_abort_failed", "fatal_exit_deadline",
    "nccl_collective", "nccl_snapshot", "nccl_snapshot_unavailable",
    "scheduler_snapshot", "scheduler_snapshot_unavailable",
    "gpu_event_query_failed",
    "diagnostic_delivery_failed",
    # A worker answers after its warmup; a Triton kernel compiled after that.
    "worker_ready", "jit_compile",
} | {
    # The model gate's own events (fetch-model, wait-for-model), forwarded.
    "model_fetch_started", "model_fetch_retry", "model_fetch_complete", "model_fetch_failed",
    "model_verified", "model_prefetched", "model_check_failed",
}
GATE_EVENTS = {"model_fetch_started", "model_fetch_retry", "model_fetch_complete", "model_fetch_failed",
               "model_verified", "model_prefetched", "model_check_failed"}
NUMBER_FIELDS = {"rank", "code", "count", "bytes", "queue_depth", "sequence", "duration_ms",
                 "age_ms", "gpu_pending_ms", "thread", "frame", "line", "rejected",
                 "created_ns", "started_ns", "completed_ns", "timeout_ms",
                 "stage_code", "batch_size", "input_tokens", "output_tokens",
                 "step_age_ms", "last_step_ms", "exported", "dropped", "pending", "failures", "group_id",
                 # worker_ready, and the model gate's events.
                 "load_seconds", "gpus", "attempt", "http_status", "files", "size_bytes", "downloaded",
                 "kept", "expected_size", "got_size"}
# String fields, each with its exact pattern. Each value is a fixed name, a
# name of the pinned model manifest, the model server's host name, or a
# SHA-256 of model bytes; never a URL, a path of the pod or free text.
STRING_FIELDS = {
    "kernel": re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}"),
    "file": re.compile(r"[A-Za-z0-9_.-]{1,128}(/[A-Za-z0-9_.-]{1,128}){0,8}"),
    "host": re.compile(r"[a-z0-9]([a-z0-9.-]{0,251}[a-z0-9])?"),
    "error_class": re.compile(r"http_error|connection|timeout|size_mismatch|digest_mismatch|io|manifest_digest"
                              r"|manifest_invalid|unsafe_path|unavailable|writable|missing|extra|unexpected_file"
                              r"|index_invalid|root|root_mismatch|range_unsupported"),
    "expected_sha256": re.compile(r"[0-9a-f]{64}"),
    "got_sha256": re.compile(r"[0-9a-f]{64}"),
}
COLLECTIVES = {"all_reduce", "broadcast", "reduce", "all_gather", "reduce_scatter",
               "all_to_all", "send", "recv", "barrier"}
CODE_LOCATIONS = set()
RUN_ID = secrets.token_hex(16)
SOURCE_REVISION = os.environ.get("CI_DIAGNOSTIC_SOURCE_REVISION", "")
if not re.fullmatch(r"[0-9a-f]{40}", SOURCE_REVISION):
    SOURCE_REVISION = "unknown"
LOG_SINK = None
LOG_STDOUT = None
LOG_LOCK = threading.Lock()
INHERITED_ENV = {"PATH", "LD_LIBRARY_PATH", "HOME", "LANG", "LC_ALL", "TZ", "VIRTUAL_ENV",
                 "PYTHONDONTWRITEBYTECODE", "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES",
                 "NVIDIA_REQUIRE_CUDA", "SGLANG_PAIR_SLOW_STEP_MS"}


def new_generation(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    previous = sorted((path for path in directory.glob("generation-*")
                       if not path.is_symlink() and path.is_dir()),
                      key=lambda path: path.stat().st_mtime_ns, reverse=True)
    # The run volume is small. Keep the last generation for diagnosis, plus
    # the new generation, so repeated restarts cannot fill it with old files.
    for path in previous[1:]:
        shutil.rmtree(path)
    return Path(tempfile.mkdtemp(prefix="generation-", dir=directory))


def reviewed_event(value: object) -> dict | None:
    """Reject whole records, rather than try to remove sensitive substrings."""
    if type(value) is not dict or not {"event", "role"} <= value.keys():
        return None
    if value.keys() - ({"event", "role", "location", "op", "state"} | NUMBER_FIELDS | STRING_FIELDS.keys()):
        return None
    for name in value.keys() & STRING_FIELDS.keys():
        if (type(value[name]) is not str or STRING_FIELDS[name].fullmatch(value[name]) is None
                or (name == "file" and ".." in value[name].split("/"))):
            return None
    if type(value["event"]) is not str or type(value["role"]) is not str:
        return None
    if value["event"] not in EVENTS or value["role"] not in ROLES | {"pair"}:
        return None
    if "location" in value:
        if value["event"] != "stack_frame" or type(value["location"]) is not str or value["location"] not in CODE_LOCATIONS:
            return None
    elif value["event"] == "stack_frame":
        return None
    if "op" in value or "state" in value or value["event"] == "nccl_collective":
        if value["event"] != "nccl_collective" or type(value.get("op")) is not str or value["op"] not in COLLECTIVES:
            return None
        if type(value.get("state")) is not str or value["state"] not in {"scheduled", "started", "completed"}:
            return None
        if not {"rank", "sequence", "count"} <= value.keys():
            return None
    for name in value.keys() & NUMBER_FIELDS:
        if type(value[name]) is not int or not -(2**63) < value[name] < 2**63:
            return None
    if "line" in value and not 1 <= value["line"] <= 1000000:
        return None
    return value


def emit(event: str, role: str = "pair", **fields) -> None:
    value = reviewed_event({"event": event, "role": role, **fields})
    if value is None:
        raise ValueError("invalid diagnostic record")
    # A generated timestamp is the only field added outside the fixed schema.
    record = {"timestamp_ns": time.time_ns(), "run_id": RUN_ID,
              "source_revision": SOURCE_REVISION, **value}
    with LOG_LOCK:
        if LOG_STDOUT is None:
            print(json.dumps(record, separators=(",", ":")), flush=True)
        else:
            LOG_STDOUT.write(record)
        if LOG_SINK is not None:
            LOG_SINK.submit(record)


def gate_event(value: object) -> dict | None:
    """One model gate event as this supervisor emits it, or None.

    The event must be one of GATE_EVENTS. Null fields are left out (the gate
    tools write every key of their event); every other field must pass
    reviewed_event. The role is always the pair's.
    """
    if type(value) is not dict or type(value.get("event")) is not str or value["event"] not in GATE_EVENTS \
            or "role" in value:
        return None
    return reviewed_event({**{key: item for key, item in value.items() if item is not None}, "role": "pair"})


def forward_gate_events(stream) -> None:
    """Read the model gate's stdout until it closes; emit each reviewed event, drop every other line."""
    try:
        while True:
            line = stream.readline(4097)
            if not line:
                return
            if len(line) > 4096:
                while line and not line.endswith(b"\n"):
                    line = stream.readline(4097)
                continue
            try:
                value = gate_event(json.loads(line))
            except (ValueError, UnicodeError, TypeError, RecursionError):
                continue
            if value is not None:
                emit(**value)
    except (OSError, ValueError):
        return


class PrivateStatusServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        # The base server prints an exception and peer address to stderr.
        emit("status_request_failed")


def assigned_gpus() -> list[str]:
    """Enumerate only CUDA-visible devices; do not use host physical indices."""
    driver = ctypes.CDLL("libcuda.so.1")
    count = ctypes.c_int()
    if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)):
        raise RuntimeError("CUDA enumeration failed")
    devices = []
    for ordinal in range(count.value):
        device = ctypes.c_int()
        uuid = (ctypes.c_ubyte * 16)()
        if driver.cuDeviceGet(ctypes.byref(device), ordinal) or driver.cuDeviceGetUuid_v2(ctypes.byref(uuid), device):
            raise RuntimeError("CUDA device identity failed")
        raw = bytes(uuid).hex()
        devices.append("GPU-" + "-".join((raw[:8], raw[8:12], raw[12:16], raw[16:20], raw[20:])))
    return devices


def validate_config(config: dict) -> None:
    if set(config) - {"parallelStart"} != {"workers", "modelGate", "statusPort", "progressTimeoutSeconds",
                                           "startupTimeoutSeconds", "shutdownTimeoutSeconds"}:
        raise ValueError("invalid pair configuration")
    if type(config.get("parallelStart", False)) is not bool:
        raise ValueError("invalid pair configuration")
    if not config["modelGate"] or any(type(v) is not str for v in config["modelGate"]):
        raise ValueError("model verification command is required")
    workers = config["workers"]
    if not isinstance(workers, list) or not 2 <= len(workers) <= 8 or not all(isinstance(w, dict) for w in workers):
        raise ValueError("one decode worker and at least one prefill worker are required")
    roles = [w.get("role") for w in workers]
    if roles.count("decode") != 1 or roles.count("prefill") != len(workers) - 1:
        raise ValueError("one decode worker and at least one prefill worker are required")
    ports = {config["statusPort"]}
    for w in workers:
        if set(w) != {"role", "gpus", "ranks", "port", "command", "env"}:
            raise ValueError("invalid worker configuration")
        if type(w["gpus"]) is not int or not 1 <= w["gpus"] <= 8 or w["ranks"] != w["gpus"]:
            raise ValueError("unsupported worker ranks")
        if w["port"] in ports or type(w["port"]) is not int or not 1024 <= w["port"] <= 65534:
            raise ValueError("invalid worker port")
        ports.add(w["port"])
        if not w["command"] or any(type(v) is not str for v in w["command"]):
            raise ValueError("invalid worker command")
        unsafe_flags = {"--log-requests", "--log-requests-target", "--enable-trace",
                        "--crash-dump-folder", "--debug-tensor-dump-output-folder"}
        for argument in w["command"]:
            flag = argument.split("=", 1)[0].replace("_", "-")
            if flag.startswith("--") and any(blocked.startswith(flag) for blocked in unsafe_flags):
                raise ValueError("unreviewed diagnostic output is disabled")
        if type(w["env"]) is not dict or any(type(v) is not str for v in w["env"].values()):
            raise ValueError("invalid worker environment")
        if any(k.startswith("SGLANG_PAIR_") or k in {"CUDA_VISIBLE_DEVICES", "SGLANG_HOST_IP"} for k in w["env"]):
            raise ValueError("worker overrides pair controls")
        if any(any(part in k for part in ("DUMP", "TRACE", "PROFILER", "LOG_REQUEST", "DEBUG_INFO",
                                          "REPRO", "SAVE_ARGS", "LOGGING_CONFIG"))
               or k in {"NCCL_DEBUG_FILE", "TORCH_COMPILE_DEBUG", "TORCH_LOGS", "TORCH_LOGS_OUT",
                        "PYTHONFAULTHANDLER"} for k in w["env"]):
            raise ValueError("unreviewed diagnostic artifacts are disabled")
    if type(config["statusPort"]) is not int or not 1024 <= config["statusPort"] <= 65534:
        raise ValueError("invalid status port")
    for key in ("progressTimeoutSeconds", "startupTimeoutSeconds", "shutdownTimeoutSeconds"):
        if type(config[key]) is not int or not 1 <= config[key] <= 86400:
            raise ValueError("invalid timeout")


def worker_keys(workers: list[dict]) -> list[str]:
    """Each worker's name: its role, or role plus index when the role has several workers (prefill0, prefill1)."""
    counts = {role: sum(w["role"] == role for w in workers) for role in ROLES}
    seen = dict.fromkeys(ROLES, 0)
    keys = []
    for w in workers:
        keys.append(w["role"] if counts[w["role"]] == 1 else f"{w['role']}{seen[w['role']]}")
        seen[w["role"]] += 1
    return keys


def rank_bases(workers: list[dict]) -> list[int]:
    """Each worker's first rank within its role. Workers of one role number their ranks apart,
    so their progress files ({role}-{rank}.json) and diagnostics never collide."""
    used = dict.fromkeys(ROLES, 0)
    bases = []
    for w in workers:
        bases.append(used[w["role"]])
        used[w["role"]] += w["ranks"]
    return bases


def _env_float(name: str, default: float, minimum: float = 0.0) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if math.isfinite(value) and value >= minimum else default


def _env_int(name: str, default: int, minimum: int = 0) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value >= minimum else default


SLOW_STEP_MS = _env_int("SGLANG_PAIR_SLOW_STEP_MS", 250, minimum=0)
SLOW_STEP_WINDOW_SECONDS = _env_float("SGLANG_PAIR_SLOW_STEP_WINDOW_SECONDS", 15.0, minimum=1.0)
SLOW_STEP_MIN_COUNT = _env_int("SGLANG_PAIR_SLOW_STEP_MIN_COUNT", 3, minimum=1)
INFLIGHT_SLOW_STEP_MS = _env_int("SGLANG_PAIR_INFLIGHT_SLOW_STEP_MS", 1000, minimum=0)
DECODE_STAGE_STALL_MS = _env_int("SGLANG_PAIR_DECODE_STAGE_STALL_MS", 5000, minimum=0)
PREFILL_INFLIGHT_SLOW_STEP_MS = _env_int("SGLANG_PAIR_PREFILL_INFLIGHT_SLOW_MS", 15000, minimum=0)
SLOW_SNAPSHOT_BURST_SAMPLES = _env_int("SGLANG_PAIR_SLOW_SNAPSHOT_BURST_SAMPLES", 5, minimum=1)
SLOW_SNAPSHOT_BURST_INTERVAL_SECONDS = _env_float("SGLANG_PAIR_SLOW_SNAPSHOT_BURST_INTERVAL_SECONDS", 0.6, minimum=0.1)
SLOW_SNAPSHOT_COOLDOWN_SECONDS = _env_float("SGLANG_PAIR_SLOW_SNAPSHOT_COOLDOWN_SECONDS", 300.0, minimum=5.0)
PROGRESS_REQUIRED_KEYS = {"pid", "state", "updated", "completed", "pending_since"}
PROGRESS_OPTIONAL_INT_KEYS = {"step_seq", "slow_step_count", "last_step_ms", "max_step_ms"}
PROGRESS_OPTIONAL_FLOAT_KEYS = {"run_batch_started", "stage_started"}
PROGRESS_OPTIONAL_KEYS = PROGRESS_OPTIONAL_INT_KEYS | PROGRESS_OPTIONAL_FLOAT_KEYS


def _valid_progress_keys(record: object) -> bool:
    if type(record) is not dict:
        return False
    keys = set(record)
    return PROGRESS_REQUIRED_KEYS <= keys <= (PROGRESS_REQUIRED_KEYS | PROGRESS_OPTIONAL_KEYS)


def rank_status(path: Path, now: float, timeout: float, known_pid: int | None) -> tuple[str, int | None, dict]:
    """Only scheduler-owned progress counts. A live HTTP frontend is insufficient."""
    empty = {"worker_state": "starting", "step_seq": 0, "slow_step_count": 0,
             "last_step_ms": 0, "max_step_ms": 0, "run_batch_started": 0.0,
             "stage_started": 0.0}
    try:
        if path.stat().st_size > 1024:
            return "failed", known_pid, empty
        record = json.loads(path.read_text())
        if not _valid_progress_keys(record):
            return "failed", known_pid, empty
        pid = record["pid"]
        if type(pid) is not int or pid <= 0 or (known_pid is not None and pid != known_pid):
            return "failed", known_pid, empty
        os.kill(pid, 0)
        for key in ("updated", "completed", "pending_since"):
            value = record[key]
            if type(value) not in {int, float} or not math.isfinite(value) or value < 0 or value > now + 1:
                return "failed", pid, empty
        state = record["state"]
        if state not in {"starting", "idle", "busy", "failed"}:
            return "failed", pid, empty
        info = {"worker_state": state}
        for key in PROGRESS_OPTIONAL_INT_KEYS:
            value = record.get(key, 0)
            if type(value) is not int or not 0 <= value < 2**63:
                return "failed", pid, empty
            info[key] = value
        for key in PROGRESS_OPTIONAL_FLOAT_KEYS:
            started = record.get(key, 0.0)
            if type(started) not in {int, float} or not math.isfinite(started) or started < 0 or started > now + 1:
                return "failed", pid, empty
            info[key] = float(started)
        if state == "failed":
            return "failed", pid, info
        if state == "starting":
            return "starting", pid, info
        if now - record["updated"] > timeout:
            return "failed", pid, info
        if state == "busy" and (not record["pending_since"] or now - record["pending_since"] > timeout):
            return "failed", pid, info
        return "ready", pid, info
    except (FileNotFoundError, ProcessLookupError):
        return ("starting" if known_pid is None else "failed"), known_pid, empty
    except (OSError, ValueError, TypeError, KeyError):
        return "failed", known_pid, empty


def rank_failure_details(path: Path, now: float, timeout: float) -> dict:
    # Codes: 1 missing/invalid record, 2 CPU heartbeat stale, 3 GPU completion
    # stale, 4 process gone, 5 worker reported failure, 6 identity/state failure.
    try:
        if path.stat().st_size > 1024:
            return {"code": 1}
        record = json.loads(path.read_text())
        if not _valid_progress_keys(record):
            return {"code": 1}
        for key in ("updated", "pending_since"):
            number = record[key]
            if type(number) not in {int, float} or not math.isfinite(number) or not 0 <= number <= now + 1:
                return {"code": 1}
        details = {"code": 6, "age_ms": min(2**63 - 1, max(0, int((now - record["updated"]) * 1000)))}
        if record["pending_since"]:
            details["gpu_pending_ms"] = min(2**63 - 1, max(0, int((now - record["pending_since"]) * 1000)))
        if type(record["pid"]) is not int or record["pid"] <= 0:
            return {"code": 1}
        try:
            os.kill(record["pid"], 0)
        except ProcessLookupError:
            details["code"] = 4
            return details
        if record["state"] == "failed":
            details["code"] = 5
        elif now - record["updated"] > timeout:
            details["code"] = 2
        elif record["state"] == "busy" and record["pending_since"] and now - record["pending_since"] > timeout:
            details["code"] = 3
        return details
    except (OSError, ValueError, TypeError, KeyError):
        return {"code": 1}


class Supervisor:
    def __init__(self, config: dict, directory: Path, devices: list[str]):
        validate_config(config)
        if len(devices) != sum(w["gpus"] for w in config["workers"]) or len(set(devices)) != len(devices):
            raise ValueError("the pair requires its exact assigned GPUs")
        self.config, self.directory, self.devices = config, directory, devices
        self.workers = config["workers"]
        self.keys = worker_keys(self.workers)
        self.bases = rank_bases(self.workers)
        self.children: dict[str, subprocess.Popen] = {}
        self.rank_pids: dict[tuple[str, int], int] = {}
        # By worker: when it was last asked, whether it answered, and when it last did (0: never).
        self.http_state: dict[str, tuple[float, bool, float]] = {}
        self.stop = threading.Event()
        self.started = time.monotonic()
        self.snapshot = ("starting", self.started)
        self.failed = False
        self.server = None
        self.events = None
        self.diagnostics = None
        # The workers (by key) that answered after their warmup (worker_ready), and the
        # roles all of whose workers did: a role's later compiles are reported.
        self.ready_workers: set[str] = set()
        self.ready_roles: set[str] = set()
        self.last_step_seq: dict[tuple[str, int], int] = {}
        self.last_slow_count: dict[tuple[str, int], int] = {}
        self.slow_steps: dict[tuple[str, int], list[float]] = {}

    def serve(self) -> None:
        supervisor = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                state, updated = supervisor.snapshot
                fresh = time.monotonic() - updated < 5
                if self.path not in {"/livez", "/readyz", "/startupz"}:
                    code = 404
                else:
                    # Restarting an unresponsive pair would end the requests it is running.
                    alive = {"ready", "unresponsive"} if self.path == "/livez" else {"ready"}
                    code = 200 if fresh and state in alive else 503
                self.send_response(code)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass  # Paths, headers and client addresses never enter logs.

        self.server = PrivateStatusServer(("0.0.0.0", self.config["statusPort"]), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def collect_events(self) -> None:
        assert self.events is not None
        while not self.stop.is_set():
            try:
                data = self.events.recv(4096)
                if len(data) >= 4096:
                    continue
                value = reviewed_event(json.loads(data))
                # Workers send error events, snapshots and jit_compile. Only this
                # supervisor reports readiness and the model gate's events; a
                # compile counts once its worker is warm (startup compiles are the warmup's).
                if value is not None and value["event"] not in GATE_EVENTS | {"worker_ready"} and (
                        value["event"] != "jit_compile" or value["role"] in self.ready_roles):
                    emit(**value)
                    if value["event"] in {"nccl_snapshot", "nccl_snapshot_unavailable"} and self.diagnostics is not None:
                        self.diagnostics.acknowledge(value["role"], value.get("rank"))
                    if value["event"] in {"watchdog_timeout", "rank_failed", "communicator_abort_started"} and self.diagnostics is not None:
                        self.diagnostics.request(self.rank_pids)
            except socket.timeout:
                continue
            except (ValueError, TypeError):
                continue
            except OSError:
                return

    def start(self) -> None:
        # Container restarts retain emptyDir data. A new generation must never
        # accept progress or socket files from the previous supervisor.
        self.directory = new_generation(self.directory)
        ranks = [(worker["role"], base + rank) for worker, base in zip(self.workers, self.bases)
                 for rank in range(worker["ranks"])]
        self.diagnostics = StackSnapshots(self.directory, ranks, emit)
        CODE_LOCATIONS.update(self.diagnostics.catalog.values())
        self.events = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.events.bind(str(self.directory / "events.sock"))
        self.events.settimeout(0.5)
        threading.Thread(target=self.collect_events, daemon=True).start()
        self.serve()
        # Model verification and the resident Engram holder belong to the same
        # application container. Its marker is private to this generation.
        ready_file = self.directory / "engram.ready"
        gate_command = [arg.replace("/run/dsv41/engram.ready", str(ready_file))
                        for arg in self.config["modelGate"]]
        gate_env = {k: v for k, v in os.environ.items() if k in INHERITED_ENV}
        # The gate's stdout holds only fetch-model's and wait-for-model's fixed
        # events (the Engram holder's output stays inside wait-for-model);
        # forward_gate_events re-checks each. Its stderr is free text: discarded.
        self.children["model"] = subprocess.Popen(gate_command, env=gate_env, stdin=subprocess.DEVNULL,
                                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                                   start_new_session=True)
        threading.Thread(target=forward_gate_events, args=(self.children["model"].stdout,), daemon=True).start()
        while not self.stop.wait(0.2):
            if self.children["model"].poll() is not None:
                emit("child_exit", code=self.children["model"].returncode)
                self.failed = True
                self.stop.set()
                return
            if ready_file.is_file() and ready_file.stat().st_size:
                break
            if time.monotonic() - self.started > self.config["startupTimeoutSeconds"]:
                emit("startup_timeout")
                self.failed = True
                self.stop.set()
                return
        offset = 0
        for index in sorted(range(len(self.workers)), key=lambda i: self.workers[i]["role"] != "prefill"):
            if self.stop.is_set():
                break
            worker, name = self.workers[index], self.keys[index]
            role = worker["role"]
            env = {k: v for k, v in os.environ.items() if k in INHERITED_ENV}
            env.update(worker["env"])
            # Disable raw native diagnostic artifacts as well as raw log streams.
            # Reviewed exporters can be added after their privacy test passes.
            for key in tuple(env):
                if key.startswith(("CUDA_COREDUMP", "CUDA_ENABLE_COREDUMP", "CUDA_ENABLE_USER_TRIGGERED_COREDUMP",
                                   "TORCH_FR_DUMP", "TORCH_NCCL_DUMP", "NCCL_DEBUG_FILE")):
                    env.pop(key)
            env.update(CUDA_VISIBLE_DEVICES=",".join(self.devices[offset:offset + worker["gpus"]]),
                       SGLANG_HOST_IP="127.0.0.1", SGLANG_PAIR_ROLE=role,
                       SGLANG_PAIR_RANK_BASE=str(self.bases[index]),
                       SGLANG_PAIR_RUN_DIR=str(self.directory),
                       SGLANG_PAIR_SLOW_STEP_MS=str(SLOW_STEP_MS),
                       TORCH_NCCL_TRACE_BUFFER_SIZE="256", TORCH_NCCL_DUMP_ON_TIMEOUT="0",
                       TORCH_NCCL_TRACE_CPP_STACK="0", TORCH_NCCL_ENABLE_TIMING="0")
            offset += worker["gpus"]
            self.children[name] = subprocess.Popen(worker["command"], env=env, stdin=subprocess.DEVNULL,
                                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                                 start_new_session=True)
            if self.config.get("parallelStart", False):
                # Load and warm all workers at once (prefills are still spawned
                # first). monitor() reports the pair starting until every rank
                # is ready, and fails it on any worker failure or the startup
                # timeout. dsv41-262k on a 4x B200: see confidential-changes.md.
                continue
            # Load and warm one worker before the next, preserving the existing
            # launch order and avoiding concurrent cold-build memory spikes.
            while not self.stop.wait(0.2):
                if self.children["model"].poll() is not None:
                    emit("child_exit", code=self.children["model"].returncode)
                    self.failed = True
                    self.stop.set()
                    break
                # A previously started worker must not sit failed throughout
                # the next worker's long compilation and warmup.
                if any(self.worker_state(previous) == "failed" for previous in range(len(self.workers))
                       if previous != index and self.keys[previous] in self.children):
                    emit("rank_failed")
                    self.failed = True
                    self.stop.set()
                    break
                state = self.worker_state(index)
                if state == "ready":
                    self.note_ready(index)
                    break
                if state == "failed" or time.monotonic() - self.started > self.config["startupTimeoutSeconds"]:
                    emit("rank_failed" if state == "failed" else "startup_timeout", role)
                    self.failed = True
                    self.stop.set()
                    break
            if self.stop.is_set():
                break

    def note_ready(self, index: int) -> None:
        """Report a worker's first readiness once (worker_ready); its role's later compiles are reported."""
        worker, key = self.workers[index], self.keys[index]
        role = worker["role"]
        if key in self.ready_workers:
            return
        self.ready_workers.add(key)
        emit("worker_ready", role, gpus=worker["gpus"],
             load_seconds=max(0, int(time.monotonic() - self.started)), **self.named(index))
        if all(k in self.ready_workers for k, w in zip(self.keys, self.workers) if w["role"] == role):
            self.ready_roles.add(role)

    def named(self, index: int) -> dict:
        """A role with several workers names the worker by its first rank."""
        return {"rank": self.bases[index]} if self.keys[index] != self.workers[index]["role"] else {}

    def should_sample_slow_decode(self, rank_key: tuple[str, int], info: dict, now: float) -> bool:
        """Return True when a busy decode rank has sustained slow steps or a blocked in-flight step."""
        if SLOW_STEP_MS <= 0:
            return False
        if info["worker_state"] != "busy":
            self.slow_steps.pop(rank_key, None)
            self.last_step_seq[rank_key] = info["step_seq"]
            self.last_slow_count[rank_key] = info["slow_step_count"]
            return False
        started = info["run_batch_started"]
        if INFLIGHT_SLOW_STEP_MS > 0 and started > 0.0 and (now - started) * 1000 >= INFLIGHT_SLOW_STEP_MS:
            return True
        stage_started = info.get("stage_started", 0.0)
        if DECODE_STAGE_STALL_MS > 0 and stage_started > 0.0 and (now - stage_started) * 1000 >= DECODE_STAGE_STALL_MS:
            return True
        seq = info["step_seq"]
        prev_seq = self.last_step_seq.get(rank_key, 0)
        if seq <= prev_seq:
            return False
        self.last_step_seq[rank_key] = seq
        window = [ts for ts in self.slow_steps.get(rank_key, ()) if now - ts <= SLOW_STEP_WINDOW_SECONDS]
        slow_count = info["slow_step_count"]
        prev_slow = self.last_slow_count.get(rank_key, 0)
        self.last_slow_count[rank_key] = slow_count
        delta_slow = slow_count - prev_slow
        if delta_slow > 0:
            window.extend([now] * min(delta_slow, SLOW_STEP_MIN_COUNT))
        elif max(info["last_step_ms"], info["max_step_ms"]) >= SLOW_STEP_MS:
            window.append(now)
        self.slow_steps[rank_key] = window
        return len(window) >= SLOW_STEP_MIN_COUNT

    def should_sample_slow_prefill(self, info: dict, now: float) -> bool:
        """Return True when a busy prefill rank is stuck in-flight beyond the prefill threshold."""
        if PREFILL_INFLIGHT_SLOW_STEP_MS <= 0 or info["worker_state"] != "busy":
            return False
        for key in ("run_batch_started", "stage_started"):
            started = info.get(key, 0.0)
            if started > 0.0 and (now - started) * 1000 >= PREFILL_INFLIGHT_SLOW_STEP_MS:
                return True
        return False

    def worker_state(self, index: int) -> str:
        """starting, ready, failed, or unresponsive: warm and making progress, but slow to answer HTTP."""
        worker, key = self.workers[index], self.keys[index]
        role = worker["role"]
        child = self.children.get(key)
        if child is None:
            return "starting"
        code = child.poll()
        if code is not None:
            emit("child_exit", role, code=code)
            return "failed"
        states = []
        now = time.monotonic()
        checked, available, answered = self.http_state.get(key, (0.0, False, 0.0))
        progress_budget = (self.config["progressTimeoutSeconds"] if answered
                           else self.config["startupTimeoutSeconds"])
        for rank in range(self.bases[index], self.bases[index] + worker["ranks"]):
            state, pid, info = rank_status(self.directory / f"{role}-{rank}.json", now,
                                           progress_budget, self.rank_pids.get((role, rank)))
            if pid is not None:
                self.rank_pids[(role, rank)] = pid
            if state == "failed":
                details = rank_failure_details(self.directory / f"{role}-{rank}.json", now, progress_budget)
                emit("rank_progress_failed", role, rank=rank, **details)
            elif state == "ready" and role == "decode":
                if role not in self.ready_roles:
                    self.last_step_seq[(role, rank)] = info["step_seq"]
                    self.last_slow_count[(role, rank)] = info["slow_step_count"]
                elif self.should_sample_slow_decode((role, rank), info, now) and self.diagnostics is not None:
                    self.diagnostics.request_burst(
                        self.rank_pids, target_roles={"decode"},
                        samples=SLOW_SNAPSHOT_BURST_SAMPLES,
                        interval_seconds=SLOW_SNAPSHOT_BURST_INTERVAL_SECONDS,
                        cooldown_seconds=SLOW_SNAPSHOT_COOLDOWN_SECONDS, now=now,
                    )
            elif state == "ready" and role == "prefill" and role in self.ready_roles:
                if self.should_sample_slow_prefill(info, now) and self.diagnostics is not None:
                    self.diagnostics.request_burst(
                        self.rank_pids, target_roles={"prefill"},
                        samples=SLOW_SNAPSHOT_BURST_SAMPLES,
                        interval_seconds=SLOW_SNAPSHOT_BURST_INTERVAL_SECONDS,
                        cooldown_seconds=SLOW_SNAPSHOT_COOLDOWN_SECONDS, now=now,
                    )
            states.append(state)
        if "failed" in states:
            return "failed"
        if "starting" in states:
            return "starting"
        # HTTP availability is necessary, but never sufficient. This poll is
        # outside the status handler and has a short, bounded socket timeout.
        if now - checked >= 2:
            # Startup must include SGLang's warmup, not merely HTTP startup.
            # Once proven, fast frontend availability plus rank progress is
            # sufficient; do not generate inference in each liveness request.
            connection = http.client.HTTPConnection("127.0.0.1", worker["port"],
                                                    timeout=0.5 if answered else 3)
            was_available = available
            try:
                connection.request("GET", "/v1/models" if answered else "/health")
                available = connection.getresponse().status == 200
            except (OSError, http.client.HTTPException):
                available = False
            finally:
                connection.close()
            if available:
                answered = now
            elif was_available:
                emit("status_request_failed", role, age_ms=int((now - answered) * 1000), **self.named(index))
            self.http_state[key] = (now, available, answered)
        if available:
            return "ready"
        if not answered:
            return "starting"
        # A burst can hold up the HTTP server of a worker whose ranks are making
        # progress. It is failed only once silent for as long as a rank may be.
        if now - answered <= self.config["progressTimeoutSeconds"]:
            return "unresponsive"
        emit("status_request_failed", role, age_ms=int((now - answered) * 1000), **self.named(index))
        return "failed"

    def monitor(self) -> int:
        while not self.stop.wait(0.5):
            states = [self.worker_state(index) for index in range(len(self.workers))]
            # With parallelStart, readiness is first seen here, not in start().
            for index, worker_state in enumerate(states):
                if worker_state == "ready":
                    self.note_ready(index)
            if self.children["model"].poll() is not None:
                emit("child_exit", code=self.children["model"].returncode)
                states.append("failed")
            now = time.monotonic()
            state = next(s for s in ("failed", "starting", "unresponsive", "ready") if s in states)
            if state == "starting" and now - self.started > self.config["startupTimeoutSeconds"]:
                emit("startup_timeout")
                state = "failed"
            self.snapshot = (state, now)
            if state == "failed":
                emit("progress_stale")
                self.failed = True
                self.snapshot = ("failed", time.monotonic())
                if self.diagnostics is not None:
                    self.diagnostics.request(self.rank_pids)
                    time.sleep(SNAPSHOT_SECONDS + 0.2)
                self.stop.set()
        self.snapshot = ("failed", time.monotonic())
        return 1 if self.failed else 0

    def shutdown(self) -> None:
        self.stop.set()
        self.snapshot = ("failed", time.monotonic())
        # Signal groups even when their leaders exited; schedulers must not
        # survive an HTTP supervisor and keep the pair's GPU allocations alive.
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for child in self.children.values():
                try:
                    os.killpg(child.pid, sig)
                except ProcessLookupError:
                    pass
            if sig == signal.SIGTERM:
                deadline = time.monotonic() + self.config["shutdownTimeoutSeconds"]
                while time.monotonic() < deadline:
                    if all(p.poll() is not None for p in self.children.values()):
                        # Leaders can exit before their descendants. Still send
                        # the bounded SIGKILL below to every original group.
                        break
                    time.sleep(0.1)
        reap_deadline = time.monotonic() + 5
        for child in self.children.values():
            try:
                child.wait(timeout=max(0, reap_deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                emit("shutdown_timeout")
        # PID 1 adopts grandchildren after their worker leader exits. Reap only
        # after Popen has collected the leaders' exit status.
        try:
            while os.waitpid(-1, os.WNOHANG)[0]:
                pass
        except ChildProcessError:
            pass
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
        if self.events is not None:
            self.events.close()
        if self.diagnostics is not None:
            self.diagnostics.close()
        for path in self.directory.glob("*"):
            if path.is_file() or path.is_socket():
                path.unlink(missing_ok=True)


def main() -> int:
    global LOG_SINK, LOG_STDOUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-json", required=True)
    parser.add_argument("--run-dir", type=Path, default=Path("/run/dsv41/pair"))
    args = parser.parse_args()
    supervisor = None
    try:
        # Core files can include prompts, tensors and credentials. No raw core
        # file belongs to the reviewed error-only diagnostics profile.
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        LOG_STDOUT = NonblockingStdout()
        LOG_SINK = LogSink.from_environment()
        supervisor = Supervisor(json.loads(args.config_json), args.run_dir, assigned_gpus())
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGQUIT):
            signal.signal(sig, lambda *_: supervisor.stop.set())
        supervisor.start()
        return supervisor.monitor()
    except Exception:
        emit("supervisor_failed")  # Never format exceptions or configuration.
        return 1
    finally:
        if supervisor is not None:
            supervisor.shutdown()
        if LOG_SINK is not None:
            delivery = LOG_SINK.close(timeout=1)
            LOG_SINK = None
            if delivery["dropped"] or delivery["pending"] or delivery["failures"]:
                emit("diagnostic_delivery_failed", **delivery)


if __name__ == "__main__":
    raise SystemExit(main())
