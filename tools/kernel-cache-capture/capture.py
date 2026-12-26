#!/usr/bin/env python3
"""Capture the warm kernel cache (the seed) of an engine image and launch plan on a GPU builder.

    tools/kernel-cache-capture/capture.py \
      --engine-image ghcr.io/confidential-dot-ai/confidential-sglang/engine@sha256:<64 hex> \
      --plan dsv41-b300-4x-ced-1214 --pair-spec pair-container.json \
      --builder root@<builder> --ssh-key <key> --known-hosts <file> \
      --model-device /dev/<model volume disk> --verity-salt <hex> --verity-data-blocks <n> \
      --manifest-script <confidential-inference>/scripts/kernel-cache-manifest.py --out out/

The builder is a plain GPU VM with Docker and the NVIDIA CDI spec, reachable
over SSH (README.md). The command copies guest/ there and runs the pair of
--pair-spec, the rendered sglang-pair container of this engine image and plan,
unchanged except for parallelStart (--parallel-start) and env entries without a
value, which are left out. When the pair is
ready it sends one chat through the image's PD router, stops the pair, and
snapshots the plan's kernel cache. It writes manifest.json, seed.tar,
summary.json and logs.tar.gz to --out.

The seed revision is sha256-<engine image digest>-<plan>, the only form the
confidential-inference chart accepts today, or sha256-<kernel
fingerprint>-<plan> with --key fingerprint (guest/fingerprint.py, computed in
the image on the builder first). With --seed-url-template, a seed whose URL
answers 200 is not captured again.

--dry-run checks the inputs (and runs the --manifest-script check when the
script is given) and prints the guest parameters and the effective pair spec
without connecting to the builder.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
import tempfile
import urllib.error
import urllib.request
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMAGE = re.compile(r"^[^@\s]+@sha256:(?P<digest>[0-9a-f]{64})$")
PLAN = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
# A model mount path goes into a docker --mount option, so no commas, spaces or dot segments.
MOUNT_PATH = re.compile(r"^(/[A-Za-z0-9_-][A-Za-z0-9._-]*)+$")
SUPERVISOR = "/usr/local/bin/sglang-pair"
# The worker flags the chart sets itself (confidential-inference scripts/recipe-values.py PAIR_CHART_FLAGS).
CHART_FLAGS = ("--model-path", "--served-model-name", "--host", "--warmups")
# Their values: --model-path is the model gate's --path, --served-model-name a plain name.
CHART_HOST, CHART_WARMUP = "0.0.0.0", "confidential_cold_path"
SERVED_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
# The worker env that sglang-pair sets itself (recipe-values.py PAIR_ENV).
PAIR_ENV = ("CUDA_VISIBLE_DEVICES", "SGLANG_HOST_IP")
# The pair container's own env as the chart renders it, the only names the capture runs.
SPEC_ENV = ("HOME", "HOSTNAME")
# Compiler caches whose default is outside SGLANG_CACHE_DIR: each worker sets them inside it, as the
# plans do (confidential/layouts), so the seed holds them.
CACHE_ENV = ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "FLASHINFER_WORKSPACE_BASE", "CUDA_CACHE_PATH",
             "SGLANG_JIT_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "CUTE_DSL_CACHE_DIR")
# Other compiler caches: inside SGLANG_CACHE_DIR when set (DG_JIT_CACHE_DIR is a PATH-style list).
OPTIONAL_CACHE_ENV = ("TILELANG_CACHE_DIR", "TVM_FFI_CACHE_DIR", "DG_JIT_CACHE_DIR", "SGLANG_DG_CACHE_DIR",
                      "SGLANG_CUTE_AOT_CACHE_DIR", "TRITON_HOME", "HUMMING_CACHE_DIR", "HUMMING_TMP_DIR")
# The arch-list variables that guest/fingerprint.py reads from the image's environment.
ARCH_VARIABLES = ("TORCH_CUDA_ARCH_LIST", "FLASHINFER_CUDA_ARCH_LIST", "CUDA_ARCH_LIST")
# The chart runs the pair as this user (the engine image's uid).
UID = 1001
BLOCK = 4096
# The model gate the chart renders for a C8s verity model volume: wait-for-model with these options,
# then `--` and the Engram holder (python, holder, --model <path>, --ready-file READY_FILE).
GATE = "/usr/local/bin/wait-for-model"
GATE_OPTIONS = ("--path", "--timeout-seconds", "--poll-seconds", "--expected-repository", "--expected-revision",
                "--revision-metadata", "--expected-file", "--expected-verity-root", "--gpu-metrics-port",
                "--prefetch-threads")
READY_FILE = "/run/dsv41/engram.ready"
# The capture's own bounds: the smoke phase (capture.sh: 12 tries of 120 s plus 10 s) and the wait
# for the pair to stop. A capture pair serves nothing, so it needs much less than the chart's
# shutdown grace; a slower stop fails the capture instead of running past the workflow's job limit.
SMOKE_SECONDS = 12 * 130
STOP_SECONDS = 600


class InputError(ValueError):
    pass


def revision(engine_image: str, plan: str) -> str:
    match = IMAGE.fullmatch(engine_image)
    if match is None:
        raise InputError(f"the engine image is not digest-pinned (repository@sha256:<64 hex>): {engine_image}")
    if PLAN.fullmatch(plan) is None:
        raise InputError(f"the plan is not a plan name: {plan!r}")
    return f"sha256-{match['digest']}-{plan}"


def seed_url_template(template: str) -> str:
    if not template.startswith(("https://", "http://")) or "{revision}" not in template:
        raise InputError("--seed-url-template is not an http(s) URL with {revision}")
    return template


def seed_exists(template: str, ref: str) -> bool:
    """True when <template with {revision} = ref> answers 200, False on 404."""
    url = template.replace("{revision}", ref)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60):
            return True
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return False
        raise


def flag(argv: list[str], name: str) -> str | None:
    """The value of `name` in argv, written as name=value or as name value."""
    for index, item in enumerate(argv):
        if item.startswith(name + "="):
            return item[len(name) + 1:]
        if item == name and index + 1 < len(argv):
            return argv[index + 1]
    return None


def pair_config(spec: dict) -> tuple[dict, int]:
    """The supervisor config of the spec and the index of its --config-json argument.

    The args must be the chart's: one --config-json (the supervisor takes the last one, so a
    second could run a config this check never saw) and at most a --run-dir below /tmp."""
    args = spec.get("args")
    if not isinstance(args, list) or not all(isinstance(item, str) for item in args):
        raise InputError("the pair spec's args are not a list of strings")
    found, skip = [], False
    for index, item in enumerate(args):
        if skip:
            skip = False
        elif item.startswith("--config-json="):
            found.append((index, item[len("--config-json="):]))
        elif item == "--config-json" and index + 1 < len(args):
            found.append((index, args[index + 1]))
            skip = True
        elif not (item.startswith("--run-dir=/tmp/") and MOUNT_PATH.fullmatch(item[len("--run-dir="):])):
            raise InputError(f"the pair spec has an argument the capture does not take: {item!r}")
    if len(found) != 1:
        raise InputError(f"the pair spec has {len(found)} --config-json arguments, not one")
    index, text = found[0]
    try:
        config = json.loads(text)
    except ValueError as error:
        raise InputError(f"the pair spec's --config-json is not JSON: {error}") from None
    if not isinstance(config, dict) or not isinstance(config.get("workers"), list) or not all(
            isinstance(worker, dict) for worker in config["workers"]):
        raise InputError("the pair spec's --config-json is not an object with a workers list")
    check_numbers(config)
    return config, index


def integer(value: object, low: int, high: int, what: str) -> int:
    if type(value) is not int or not low <= value <= high:
        raise InputError(f"{what} is not an integer from {low} to {high}: {value!r}")
    return value


def check_numbers(config: dict) -> None:
    """The supervisor's bounds (pair_supervisor.validate_config) on the config's numbers, checked
    here because capture.sh uses some of them as root before the supervisor runs."""
    integer(config.get("statusPort", 8050), 1024, 65534, "statusPort")
    for key in ("progressTimeoutSeconds", "startupTimeoutSeconds", "shutdownTimeoutSeconds"):
        if key in config:
            integer(config[key], 1, 86400, key)
    if type(config.get("parallelStart", False)) is not bool:
        raise InputError(f"parallelStart is not a boolean: {config['parallelStart']!r}")
    for index, worker in enumerate(config["workers"]):
        if worker.get("role") not in ("prefill", "decode"):
            raise InputError(f"worker {index} role is not prefill or decode: {worker.get('role')!r}")
        integer(worker.get("gpus"), 1, 8, f"worker {index} gpus")
        if worker.get("ranks") != worker["gpus"]:
            raise InputError(f"worker {index} ranks is not its gpus: {worker.get('ranks')!r}")
        integer(worker.get("port"), 1024, 65534, f"worker {index} port")


def set_config(args: list[str], index: int, config: dict) -> None:
    text = json.dumps(config, separators=(",", ":"))
    if args[index].startswith("--config-json="):
        args[index] = "--config-json=" + text
    else:
        args[index + 1] = text


def effective_spec(spec: dict, engine_image: str, parallel_start: bool | None) -> tuple[dict, list[str]]:
    """The spec to run and the differences from the given one; refuses a spec of another image."""
    digest = engine_image.split("@", 1)[1]
    if spec.get("image", "").split("@")[-1] != digest:
        raise InputError(f"the pair spec runs {spec.get('image')!r}, not {engine_image}")
    command = spec.get("command")
    if not isinstance(command, list) or len(command) != 2 or command[1] != SUPERVISOR or not isinstance(
            command[0], str) or MOUNT_PATH.fullmatch(command[0]) is None:
        raise InputError(f"the pair spec's command is not <python> {SUPERVISOR}: {command!r}")
    env = spec.get("env") or []
    if not all(isinstance(item, dict) and set(item) == {"name", "value"} and item["name"] in SPEC_ENV
               and isinstance(item["value"], str) for item in env):
        raise InputError(f"the pair spec's env is not plain values of {SPEC_ENV}: {env!r}")
    config, index = pair_config(spec)
    differences = []
    out = json.loads(json.dumps(spec))
    if parallel_start is not None and config.get("parallelStart", False) != parallel_start:
        config["parallelStart"] = parallel_start
        differences.append(f"parallelStart set to {str(parallel_start).lower()}")
    set_config(out["args"], index, config)
    return out, differences


def cache_dir(config: dict) -> str:
    """SGLANG_CACHE_DIR of the workers: one directory under /tmp for all of them."""
    found = {worker.get("env", {}).get("SGLANG_CACHE_DIR") for worker in config.get("workers", [])}
    if len(found) != 1 or None in found:
        raise InputError(f"the workers do not share one SGLANG_CACHE_DIR: {sorted(map(str, found))}")
    directory = found.pop()
    if not directory.startswith("/tmp/") or ".." in directory.split("/"):
        raise InputError(f"SGLANG_CACHE_DIR is not below /tmp: {directory}")
    for index, worker in enumerate(config["workers"]):
        env = worker.get("env") or {}
        missing = [name for name in CACHE_ENV if name not in env]
        if missing:
            raise InputError(f"worker {index} does not set {missing} inside SGLANG_CACHE_DIR")
        for name in (*CACHE_ENV, *OPTIONAL_CACHE_ENV):
            for path in (env.get(name) or "").split(":") if name in env else []:
                if not path.startswith(directory + "/") or ".." in path.split("/"):
                    raise InputError(f"worker {index} {name} is not inside SGLANG_CACHE_DIR {directory}: {path}")
    return directory


def model_gate(config: dict, python: str) -> tuple[str, str]:
    """The model mount path and the pinned verity root of the pair's model gate.

    The gate runs in the pair with the model mounted and host networking, so it must be the
    chart's command for a verity model volume and nothing else: GATE with only GATE_OPTIONS (as
    --name=value), then `--` and the Engram holder run by the pair's `python`."""
    gate = config.get("modelGate")
    if not isinstance(gate, list) or not all(isinstance(item, str) for item in gate) or "--" not in gate:
        raise InputError("the model gate is not a list of strings with --")
    split = gate.index("--")
    options, holder = gate[1:split], gate[split + 1:]
    if gate[0] != GATE:
        raise InputError(f"the model gate does not run {GATE} (a pair spec rendered without a kernel cache seed "
                         f"or a model download): {gate[0]!r}")
    for option in options:
        if option.partition("=")[0] not in GATE_OPTIONS or "=" not in option:
            raise InputError(f"the model gate has an option the capture does not take: {option!r}")
    path, root = flag(options, "--path"), flag(options, "--expected-verity-root")
    if not path:
        raise InputError("the model gate has no --path")
    if MOUNT_PATH.fullmatch(path) is None:
        raise InputError(f"the model gate's --path is not a plain absolute path: {path!r}")
    if root is None or HEX64.fullmatch(root) is None:
        raise InputError("the model gate pins no --expected-verity-root (a verity model volume)")
    if (len(holder) != 6 or holder[0] != python or MOUNT_PATH.fullmatch(holder[1]) is None
            or holder[2:] != ["--model", path, "--ready-file", READY_FILE]):
        raise InputError(f"the model gate does not end with the Engram holder: {holder!r}")
    return path, root


def smoke_router(config: dict) -> tuple[list[str], str]:
    """The PD router arguments of the pair's workers, and the served model name."""
    args, names = [], set()
    for worker in config.get("workers", []):
        command = worker.get("command", [])
        mode, port = flag(command, "--disaggregation-mode"), flag(command, "--port")
        names.add(flag(command, "--served-model-name"))
        if mode == "prefill":
            args += ["--prefill", f"http://127.0.0.1:{port}", flag(command, "--disaggregation-bootstrap-port") or "none"]
        elif mode == "decode":
            args += ["--decode", f"http://127.0.0.1:{port}"]
        else:
            raise InputError(f"a worker has no prefill or decode --disaggregation-mode: {mode!r}")
    if len(names) != 1 or None in names:
        raise InputError(f"the workers do not serve one model name: {sorted(map(str, names))}")
    return args, names.pop()


def check_manifest_script(script: Path, plan: str) -> None:
    """Run the manifest script on a one-file cache before the long capture: it must take the
    stand-in image reference that the fingerprint key passes and write the revision and files."""
    stand_in = "0" * 64
    with tempfile.TemporaryDirectory() as directory:
        (Path(directory) / "triton").mkdir()
        (Path(directory) / "triton/k").write_bytes(b"k")
        result = subprocess.run([sys.executable, str(script), directory, "--repository", "confidential-ai/kernel-cache",
                                 "--engine-image", f"kernel-cache@sha256:{stand_in}", "--plan", plan],
                                capture_output=True, text=True)
    try:
        manifest = json.loads(result.stdout)
        ok = (manifest["immutable_revision"] == f"sha256-{stand_in}-{plan}" and manifest["files"] ==
              [{"content_sha256": hashlib.sha256(b"k").hexdigest(), "path": "triton/k", "size": 1}])
    except (ValueError, KeyError, TypeError):
        ok = False
    if result.returncode != 0 or not ok:
        raise InputError(f"{script} does not write the expected manifest: {result.stderr.strip() or result.stdout[:200]}")


def flag_items(command: list[str]) -> list[tuple[str, tuple[str, ...]]]:
    """The flags of a launch_server argv as (flag, values), in order, without CHART_FLAGS."""
    items: list[tuple[str, list[str]]] = []
    for item in command:
        if item.startswith("--"):
            name, eq, value = item.partition("=")
            items.append((name, [value] if eq else []))
        elif items:
            items[-1][1].append(item)
    return [(name, tuple(values)) for name, values in items if name not in CHART_FLAGS]


def chart_flags(command: list[str], model_path: str) -> None:
    """The CHART_FLAGS of a worker command: each once, as the chart writes them (--flag=value)."""
    values = {}
    for item in command:
        raw = item.partition("=")[0]
        name = raw.replace("_", "-")
        if any(name == chart or chart.startswith(name) and name.startswith("--") and len(name) > 2
               for chart in CHART_FLAGS):
            if raw not in CHART_FLAGS or "=" not in item or name in values:
                raise InputError(f"a worker sets {name} other than once as {name}=<value>")
            values[name] = item.partition("=")[2]
    if values.keys() != set(CHART_FLAGS):
        raise InputError(f"a worker does not set {sorted(set(CHART_FLAGS) - values.keys())}")
    if (values["--model-path"] != model_path or values["--host"] != CHART_HOST
            or values["--warmups"] != CHART_WARMUP or SERVED_NAME.fullmatch(values["--served-model-name"]) is None):
        raise InputError(f"a worker's {values} are not the chart's (--model-path {model_path})")


def plan_for(planned: dict, plan_model: str, model: str) -> dict:
    """The plan worker with each command item and env value that is the plan's model path replaced."""
    return {**planned, "command": [model if item == plan_model else item for item in planned["command"]],
            "env": {key: model if value == plan_model else value for key, value in planned["env"].items()}}


def check_plan(layout: dict, config: dict, gpus: list[str]) -> None:
    """Refuse a spec that does not run the plan, or a builder without the plan's GPUs.

    `layout` is /opt/sglang/layouts/<plan>.json of the image and `gpus` the builder's
    `nvidia-smi --query-gpu=name,...` lines. Each worker must have its plan worker's role, GPU
    count and port, run its flags, except those the chart sets (CHART_FLAGS), and set its env,
    except what sglang-pair sets (PAIR_ENV), with the plan's model path replaced by the spec's.
    The model gate's Engram holder must be the plan's."""
    plan_workers, name = layout["plan"]["workers"], layout["layout"]
    if len(config["workers"]) != len(plan_workers):
        raise InputError(f"the pair spec has {len(config['workers'])} workers, plan {name} has {len(plan_workers)}")
    holder = config["modelGate"][config["modelGate"].index("--") + 1:]
    if holder[:2] != [layout["paths"]["python"], layout["paths"]["engram_holder"]]:
        raise InputError(f"the model gate's Engram holder {holder[:2]} is not plan {name}'s")
    for index, (worker, planned) in enumerate(zip(config["workers"], plan_workers)):
        shape = (worker["role"], worker["gpus"], worker["port"])
        planned_shape = (flag(planned["command"], "--disaggregation-mode"),
                         len(planned["env"]["CUDA_VISIBLE_DEVICES"].split(",")), planned["port"])
        if shape != planned_shape:
            raise InputError(f"worker {index} of the pair spec has role, gpus and port {shape}, "
                             f"plan {name} {planned['name']} {planned_shape}")
        command = worker["command"]
        expected = plan_for(planned, layout["paths"]["model"], flag(command, "--model-path"))
        if command[:3] != expected["command"][:3] or flag_items(command[3:]) != flag_items(expected["command"][3:]):
            raise InputError(f"worker {index} of the pair spec does not run the flags of plan {name} {planned['name']}")
        # Exactly the plan's env: an added compiler, loader or kernel switch would build another seed.
        env = worker["env"]
        planned_env = {key: value for key, value in expected["env"].items() if key not in PAIR_ENV}
        differ = sorted(key for key in env.keys() | planned_env.keys() if env.get(key) != planned_env.get(key))
        if differ:
            raise InputError(f"worker {index} of the pair spec does not set the env of plan {name} {planned['name']}: {differ}")
    target = layout["target"]
    names = [line.split(",")[0].strip() for line in gpus if line.strip()]
    if len(names) != target["gpu_count"]:
        raise InputError(f"the builder has {len(names)} GPUs, plan {name} uses {target['gpu_count']}")
    wrong = [gpu for gpu in names if not any(model in gpu for model in target["gpu_models"])]
    if wrong:
        raise InputError(f"the builder's GPUs {wrong} are not {target['gpu_models']} (plan {name})")


def guest_params(args: argparse.Namespace, spec: dict) -> dict[str, str]:
    if not args.model_device:
        raise InputError("missing: --model-device")
    config, _ = pair_config(spec)
    model_path, root = model_gate(config, spec["command"][0])
    for worker in config["workers"]:
        if not isinstance(worker.get("command"), list) or not all(isinstance(item, str) for item in worker["command"]):
            raise InputError("a worker command is not a list of strings")
        if not isinstance(worker.get("env"), dict) or not all(isinstance(value, str) for value in worker["env"].values()):
            raise InputError("a worker env is not an object of strings")
        chart_flags(worker["command"], model_path)
    router, model = smoke_router(config)
    if HEX64.fullmatch(args.verity_salt) is None:
        raise InputError("--verity-salt is not 64 hex")
    if args.verity_data_blocks <= 0:
        raise InputError("--verity-data-blocks must be positive")
    revision(args.engine_image, args.plan)
    return {
        "ENGINE": args.engine_image,
        "PLAN": args.plan,
        "MODEL_DEVICE": args.model_device,
        "MODEL_PATH": model_path,
        "VERITY_ROOT": root,
        "VERITY_SALT": args.verity_salt,
        "VERITY_DATA_BLOCKS": str(args.verity_data_blocks),
        "VERITY_HASH_OFFSET": str(args.verity_hash_offset or args.verity_data_blocks * BLOCK),
        "CACHE_DIR": cache_dir(config),
        "STATUS_PORT": str(config.get("statusPort", 8050)),
        "STOP_SECONDS": str(STOP_SECONDS),
        "WORKER_LOGS": "0" if args.no_worker_logs else "1",
        "VERIFY_SEED": "1" if args.verify_seed else "0",
        "SMOKE_ROUTER_ARGS": shlex.join(router),
        "SMOKE_MODEL": model,
        "PAIR_UID": str(UID),
        "PAIR_PYTHON": spec["command"][0],
        "PAIR_HOSTNAME": next((item["value"] for item in spec.get("env") or [] if item["name"] == "HOSTNAME"), "pair"),
        "DMSETUP": args.dmsetup,
    }


def env_file(params: dict[str, str]) -> str:
    return "".join(f"{key}={shlex.quote(value)}\n" for key, value in params.items())


class Builder:
    def __init__(self, target: str, key: Path, known_hosts: Path, work: str):
        self.ssh = ["ssh", "-i", str(key), "-o", f"UserKnownHostsFile={known_hosts}", "-o", "StrictHostKeyChecking=yes",
                    "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", target]
        self.sudo = [] if target.split("@")[0] == "root" else ["sudo", "-n"]
        self.work = work

    def run(self, *command: str, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
        remote = shlex.join([*self.sudo, *command])
        return subprocess.run([*self.ssh, remote], check=check, text=True, capture_output=capture)

    def phase(self, name: str, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
        return self.run("bash", f"{self.work}/kit/capture.sh", self.work, name, check=check, capture=capture)

    def append(self, name: str, text: str) -> None:
        subprocess.run([*self.ssh, shlex.join([*self.sudo, "tee", "-a", f"{self.work}/kit/{name}"])],
                       input=text, text=True, stdout=subprocess.DEVNULL, check=True)

    def put(self, files: dict[str, tuple[bytes, int, int]]) -> None:
        """Write <work>/kit as a tar stream (no scp or rsync needed on the builder): every file
        owned by root, with its (data, mode, group)."""
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w", format=tarfile.PAX_FORMAT) as tar:
            kit = tarfile.TarInfo("kit")
            kit.type, kit.mode = tarfile.DIRTYPE, 0o755
            tar.addfile(kit)
            for name, (data, mode, group) in files.items():
                info = tarfile.TarInfo(f"kit/{name}")
                info.size, info.mode, info.uid, info.gid = len(data), mode, 0, group
                tar.addfile(info, io.BytesIO(data))
        self.run("mkdir", "-p", "-m", "0755", self.work)
        subprocess.run([*self.ssh, shlex.join([*self.sudo, "tar", "-C", self.work, "--numeric-owner", "-xf", "-"])],
                       input=stream.getvalue(), check=True)

    def upload(self, source: Path, name: str) -> None:
        """Stream a large file to <work>/<name> (root-owned)."""
        with source.open("rb") as stream:
            subprocess.run([*self.ssh, shlex.join([*self.sudo, "sh", "-c", 'cat > "$1"', "sh", f"{self.work}/{name}"])],
                           stdin=stream, check=True)

    def get(self, name: str, out: Path) -> None:
        with out.open("wb") as stream:
            subprocess.run([*self.ssh, shlex.join([*self.sudo, "cat", f"{self.work}/{name}"])], stdout=stream, check=True)


def kit_files(params: dict[str, str], spec: dict, differences: list[str],
              manifest_script: bytes) -> dict[str, tuple[bytes, int, int]]:
    """<work>/kit: root-owned. The helpers are readable by all (the pair runs run_pair.py as uid
    UID); the pair spec only by root and the pair's group; params.env, which capture.sh sources as
    root, only by root."""
    shared = {name: (HERE / "guest" / name).read_bytes()
              for name in ("capture.sh", "run_pair.py", "snapshot.py", "fingerprint.py")}
    shared |= {"kernel-cache-manifest.py": manifest_script, "differences.json": (json.dumps(differences) + "\n").encode()}
    return {**{name: (data, 0o644, 0) for name, data in shared.items()},
            "pair-container.json": ((json.dumps(spec, indent=1) + "\n").encode(), 0o640, UID),
            "params.env": (env_file(params).encode(), 0o600, 0)}


def wait_ready(builder: Builder, seconds: int, poll: int = 60, failures: int = 5) -> None:
    deadline = time.monotonic() + seconds
    failed = 0
    while True:
        result = builder.phase("status", check=False, capture=True)
        state = result.stdout.strip()
        print(f"capture: {time.strftime('%H:%M:%SZ', time.gmtime())} {state or result.stderr.strip()}", flush=True)
        if result.returncode != 0:
            # The status poll itself failed (SSH, for example): retry a few times in a row.
            failed += 1
            if failed >= failures:
                raise RuntimeError(f"the status poll failed {failed} times in a row: {result.stderr.strip()}")
        elif state.startswith("ready"):
            return
        elif state.startswith("starting"):
            failed = 0
        else:
            raise RuntimeError(f"the pair did not become ready: {state}")
        if time.monotonic() > deadline:
            raise RuntimeError(f"the pair was not ready after {seconds} s")
        time.sleep(poll)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine-image", required=True)
    parser.add_argument("--plan", required=True, help="the launch plan (/opt/sglang/layouts/<plan>.json)")
    parser.add_argument("--pair-spec", type=Path, required=True,
                        help="the rendered sglang-pair container (JSON: image, command, args, env)")
    parser.add_argument("--key", choices=["fingerprint", "engine"], default="engine",
                        help="key the seed by the image's digest (default, what the chart accepts today) "
                        "or by its kernel fingerprint")
    parser.add_argument("--seed-url-template",
                        help="URL of a published seed with {revision}; skip the capture when it answers 200")
    parser.add_argument("--parallel-start", choices=["true", "false", "spec"], default="spec",
                        help="start the workers together, one at a time, or as the spec says (default)")
    parser.add_argument("--model-device", help="the model volume's block device on the builder")
    parser.add_argument("--verity-salt", default="")
    parser.add_argument("--verity-data-blocks", type=int, default=0)
    parser.add_argument("--verity-hash-offset", type=int, default=0, help="default: data blocks x 4096")
    parser.add_argument("--dmsetup", default="dmsetup", help="dmsetup on the builder")
    parser.add_argument("--manifest-script", type=Path, help="scripts/kernel-cache-manifest.py of the framework")
    parser.add_argument("--skip-manifest-check", action="store_true",
                        help="do not run --manifest-script here: the caller checked it (the workflow does, "
                        "in a job without the builder's secrets)")
    parser.add_argument("--verify-seed", type=Path,
                        help="seed.tar of an earlier capture of this revision: start the pair from it and record "
                        "in summary.json verify what the start and the smoke chat still compiled")
    parser.add_argument("--no-worker-logs", action="store_true",
                        help="run the image's supervisor unpatched (no worker or gate log files)")
    parser.add_argument("--builder", help="user@host of the builder")
    parser.add_argument("--ssh-key", type=Path)
    parser.add_argument("--known-hosts", type=Path)
    parser.add_argument("--work", help="a new work directory on the builder "
                        "(default /var/lib/kernel-cache-capture/<digest>-<plan>-<UTC time>)")
    parser.add_argument("--ready-timeout", type=int, default=3 * 3600)
    parser.add_argument("--out", type=Path, default=Path("kernel-cache-capture-out"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    parallel = {"true": True, "false": False, "spec": None}[args.parallel_start]
    try:
        seed = revision(args.engine_image, args.plan)
        spec, differences = effective_spec(json.loads(args.pair_spec.read_text()), args.engine_image, parallel)
        if not args.dry_run:
            missing = [name for name in ("model_device", "builder", "ssh_key", "known_hosts", "manifest_script")
                       if not getattr(args, name)]
            if missing:
                raise InputError("missing: " + ", ".join("--" + name.replace("_", "-") for name in missing))
        if args.manifest_script and not args.skip_manifest_check:
            check_manifest_script(args.manifest_script, args.plan)
        params = guest_params(args, spec)
        if args.seed_url_template:
            seed_url_template(args.seed_url_template)
            if args.verify_seed:
                raise InputError("--verify-seed captures again: it takes no --seed-url-template")
    except (InputError, OSError, ValueError) as error:
        print(f"capture: {error}", file=sys.stderr)
        return 2
    if args.dry_run:
        print(env_file(params), end="")
        shown = seed if args.key == "engine" else f"sha256-<kernel fingerprint>-{args.plan}"
        print(json.dumps({"revision": shown, "differences": differences, "spec": spec}, indent=1))
        return 0
    digest = IMAGE.fullmatch(args.engine_image)["digest"]
    # A new work directory per attempt: a failed or cancelled run never blocks the next one.
    work = args.work or f"/var/lib/kernel-cache-capture/{digest[:12]}-{args.plan}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    args.out.mkdir(parents=True, exist_ok=True)
    builder = Builder(args.builder, args.ssh_key, args.known_hosts, work)
    builder.put(kit_files(params, spec, differences, args.manifest_script.read_bytes()))
    if args.verify_seed:
        builder.upload(args.verify_seed, "kit/verify-seed.tar")
    print(f"capture: work directory {work}", flush=True)
    try:
        builder.phase("health")
        builder.phase("fingerprint")
        for name in ("fingerprint.json", "layout.json"):
            builder.get(name, args.out / name)
        builder.get("logs/gpus.csv", args.out / "gpus.csv")
        check_plan(json.loads((args.out / "layout.json").read_text()), pair_config(spec)[0],
                   (args.out / "gpus.csv").read_text().splitlines())
        if args.key == "fingerprint":
            key = json.loads((args.out / "fingerprint.json").read_text())["fingerprint"]
            seed = f"sha256-{key}-{args.plan}"
        # kernel-cache-manifest.py derives the revision from the digest of --engine-image.
        builder.append("params.env", env_file({"REVISION": seed, "MANIFEST_IMAGE": f"kernel-cache@sha256:{seed[7:71]}"}))
        print(f"capture: seed revision {seed}", flush=True)
        if args.seed_url_template and seed_exists(args.seed_url_template, seed):
            (args.out / "summary.json").write_text(json.dumps({"revision": seed, "skipped": "the seed exists"}) + "\n")
            print(f"capture: {seed} is already published; nothing to capture", file=sys.stderr)
            return 0
        builder.phase("prepare")
        builder.phase("start")
        wait_ready(builder, args.ready_timeout)
        builder.phase("smoke")
        builder.phase("stop")
        builder.phase("snapshot")
        for name in ("manifest.json", "summary.json", "seed.tar"):
            builder.get(name, args.out / name)
    except InputError as error:
        print(f"capture: {error}", file=sys.stderr)
        return 2
    finally:
        try:
            if builder.phase("logs", check=False).returncode == 0:
                builder.get("logs.tar.gz", args.out / "logs.tar.gz")
        except subprocess.CalledProcessError as error:
            print(f"capture: the logs were not fetched: {error}", file=sys.stderr)
        finally:
            builder.phase("cleanup", check=False)
    print(f"capture: {seed} -> {args.out}/manifest.json, seed.tar", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
