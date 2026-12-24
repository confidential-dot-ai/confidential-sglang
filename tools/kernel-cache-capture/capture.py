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
--pair-spec, the rendered sglang-pair container of a deployment of this engine
image, unchanged except for parallelStart (--parallel-start). When the pair is
ready it sends one chat through the image's PD router, stops the pair, and
snapshots the plan's kernel cache. It writes manifest.json, seed.tar,
summary.json and logs.tar.gz to --out.

The seed revision is sha256-<kernel fingerprint>-<plan> (guest/fingerprint.py,
computed in the image on the builder first), or sha256-<engine image
digest>-<plan> with --key engine. With --seed-url-template, a seed whose URL
answers 200 is not captured again.

--dry-run checks the inputs and prints the guest parameters and the
effective pair spec without connecting to the builder.
"""

from __future__ import annotations

import argparse
import json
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
SUPERVISOR = "/usr/local/bin/sglang-pair"
# The chart runs the pair as this user (the engine image's uid).
UID = 1001
BLOCK = 4096


class InputError(ValueError):
    pass


def revision(engine_image: str, plan: str) -> str:
    match = IMAGE.fullmatch(engine_image)
    if match is None:
        raise InputError(f"the engine image is not digest-pinned (repository@sha256:<64 hex>): {engine_image}")
    if PLAN.fullmatch(plan) is None:
        raise InputError(f"the plan is not a plan name: {plan!r}")
    return f"sha256-{match['digest']}-{plan}"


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
    args = spec.get("args") or []
    if "--config-json" not in args:
        raise InputError("the pair spec has no --config-json argument")
    index = args.index("--config-json") + 1
    return json.loads(args[index]), index


def effective_spec(spec: dict, engine_image: str, parallel_start: bool | None) -> tuple[dict, list[str]]:
    """The spec to run and the differences from the given one; refuses a spec of another image."""
    digest = engine_image.split("@", 1)[1]
    if spec.get("image", "").split("@")[-1] != digest:
        raise InputError(f"the pair spec runs {spec.get('image')!r}, not {engine_image}")
    if SUPERVISOR not in (spec.get("command") or []):
        raise InputError(f"the pair spec does not run {SUPERVISOR}")
    for item in spec.get("env") or []:
        if "value" not in item:
            raise InputError(f"the pair spec's env {item.get('name')} is not a resolved value")
    config, index = pair_config(spec)
    differences = []
    if parallel_start is not None and config.get("parallelStart", False) != parallel_start:
        config["parallelStart"] = parallel_start
        differences.append(f"parallelStart set to {str(parallel_start).lower()}")
    out = json.loads(json.dumps(spec))
    out["args"][index] = json.dumps(config, separators=(",", ":"))
    return out, differences


def cache_dir(config: dict) -> str:
    """SGLANG_CACHE_DIR of the workers: one directory under /tmp for all of them."""
    found = {worker.get("env", {}).get("SGLANG_CACHE_DIR") for worker in config.get("workers", [])}
    if len(found) != 1 or None in found:
        raise InputError(f"the workers do not share one SGLANG_CACHE_DIR: {sorted(map(str, found))}")
    directory = found.pop()
    if not directory.startswith("/tmp/") or ".." in directory.split("/"):
        raise InputError(f"SGLANG_CACHE_DIR is not below /tmp: {directory}")
    return directory


def model_gate(config: dict) -> tuple[str, str]:
    """The model mount path and the pinned verity root of the pair's model gate."""
    gate = config.get("modelGate") or []
    path, root = flag(gate, "--path"), flag(gate, "--expected-verity-root")
    if not path or not path.startswith("/"):
        raise InputError("the model gate has no --path")
    if root is None or HEX64.fullmatch(root) is None:
        raise InputError("the model gate pins no --expected-verity-root (a verity model volume)")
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


def guest_params(args: argparse.Namespace, spec: dict) -> dict[str, str]:
    config, _ = pair_config(spec)
    model_path, root = model_gate(config)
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
        "STOP_TIMEOUT": str(config.get("shutdownTimeoutSeconds", 3600)),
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

    def put(self, files: dict[str, Path]) -> None:
        """Copy files into <work>/kit as a tar stream (no scp or rsync needed on the builder)."""
        staging = Path(subprocess.run(["mktemp", "-d"], check=True, text=True, capture_output=True).stdout.strip())
        for name, source in files.items():
            (staging / name).write_bytes(source.read_bytes())
        self.run("mkdir", "-p", f"{self.work}/kit")
        tar = subprocess.Popen(["tar", "-C", str(staging), "-cf", "-", "."], stdout=subprocess.PIPE)
        subprocess.run([*self.ssh, shlex.join([*self.sudo, "tar", "-C", f"{self.work}/kit", "-xf", "-"])],
                       stdin=tar.stdout, check=True)
        if tar.wait() != 0:
            raise RuntimeError("tar of the kit failed")

    def get(self, name: str, out: Path) -> None:
        with out.open("wb") as stream:
            subprocess.run([*self.ssh, shlex.join([*self.sudo, "cat", f"{self.work}/{name}"])], stdout=stream, check=True)


def wait_ready(builder: Builder, seconds: int, poll: int = 60) -> None:
    deadline = time.monotonic() + seconds
    while True:
        state = builder.phase("status", check=False, capture=True).stdout.strip()
        print(f"capture: {time.strftime('%H:%M:%SZ', time.gmtime())} {state}", flush=True)
        if state.startswith("ready"):
            return
        if not state.startswith("starting"):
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
    parser.add_argument("--key", choices=["fingerprint", "engine"], default="fingerprint",
                        help="key the seed by the image's kernel fingerprint (default) or by its digest")
    parser.add_argument("--seed-url-template",
                        help="URL of a published seed with {revision}; skip the capture when it answers 200")
    parser.add_argument("--parallel-start", choices=["true", "false", "spec"], default="true",
                        help="start the workers together (default), one at a time, or as the spec says")
    parser.add_argument("--model-device", help="the model volume's block device on the builder")
    parser.add_argument("--verity-salt", default="")
    parser.add_argument("--verity-data-blocks", type=int, default=0)
    parser.add_argument("--verity-hash-offset", type=int, default=0, help="default: data blocks x 4096")
    parser.add_argument("--dmsetup", default="dmsetup", help="dmsetup on the builder")
    parser.add_argument("--manifest-script", type=Path, help="scripts/kernel-cache-manifest.py of the framework")
    parser.add_argument("--builder", help="user@host of the builder")
    parser.add_argument("--ssh-key", type=Path)
    parser.add_argument("--known-hosts", type=Path)
    parser.add_argument("--work", help="work directory on the builder (default /var/lib/kernel-cache-capture/<revision>)")
    parser.add_argument("--ready-timeout", type=int, default=6 * 3600)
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
        params = guest_params(args, spec)
    except (InputError, OSError, ValueError) as error:
        print(f"capture: {error}", file=sys.stderr)
        return 2
    if args.dry_run:
        print(env_file(params), end="")
        shown = seed if args.key == "engine" else f"sha256-<kernel fingerprint>-{args.plan}"
        print(json.dumps({"revision": shown, "differences": differences, "spec": spec}, indent=1))
        return 0
    digest = IMAGE.fullmatch(args.engine_image)["digest"]
    work = args.work or f"/var/lib/kernel-cache-capture/{digest[:12]}-{args.plan}"
    args.out.mkdir(parents=True, exist_ok=True)
    staging = args.out / "kit"
    staging.mkdir(exist_ok=True)
    (staging / "params.env").write_text(env_file(params))
    (staging / "pair-container.json").write_text(json.dumps(spec, indent=1) + "\n")
    (staging / "differences.json").write_text(json.dumps(differences) + "\n")
    builder = Builder(args.builder, args.ssh_key, args.known_hosts, work)
    builder.put({
        "capture.sh": HERE / "guest/capture.sh",
        "run_pair.py": HERE / "guest/run_pair.py",
        "snapshot.py": HERE / "guest/snapshot.py",
        "fingerprint.py": HERE / "guest/fingerprint.py",
        "kernel-cache-manifest.py": args.manifest_script,
        "params.env": staging / "params.env",
        "pair-container.json": staging / "pair-container.json",
        "differences.json": staging / "differences.json",
    })
    try:
        builder.phase("health")
        builder.phase("fingerprint")
        builder.get("fingerprint.json", args.out / "fingerprint.json")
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
    finally:
        builder.phase("logs", check=False)
        try:
            builder.get("logs.tar.gz", args.out / "logs.tar.gz")
        finally:
            builder.phase("cleanup", check=False)
    print(f"capture: {seed} -> {args.out}/manifest.json, seed.tar", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
