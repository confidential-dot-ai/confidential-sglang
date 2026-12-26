"""tools/kernel-cache-capture: inputs, guest parameters, snapshot rules and the supervisor patch
(python3 -m pytest confidential/tests/tools)."""

import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
TOOL = REPO / "tools/kernel-cache-capture"
DIGEST = "ab" * 32
ENGINE = f"ghcr.io/confidential-dot-ai/confidential-sglang/engine@sha256:{DIGEST}"
ROOT = "cd" * 32
SALT = "ef" * 32


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


capture = load("kernel_cache_capture", TOOL / "capture.py")
snapshot = load("kernel_cache_snapshot", TOOL / "guest/snapshot.py")
run_pair = load("kernel_cache_run_pair", TOOL / "guest/run_pair.py")
fingerprint = load("kernel_cache_fingerprint", TOOL / "guest/fingerprint.py")


PYTHON = "/opt/dsv41/bin/python"
HOLDER = "/opt/sglang/recipes/deepseek-v41/launcher/hold_engram_cache.py"


def worker(mode, port, bootstrap=None, gpus=1):
    command = [PYTHON, "-m", "sglang.launch_server", "--model-path=/mnt/models/persistent",
               "--served-model-name=org/model", "--host=0.0.0.0", "--warmups=confidential_cold_path",
               "--disaggregation-mode", mode, "--port", str(port)]
    if bootstrap:
        command += ["--disaggregation-bootstrap-port", str(bootstrap)]
    cache = "/tmp/dsv41/kernel-cache"
    return {"role": mode, "gpus": gpus, "ranks": gpus, "port": port, "command": command,
            "env": {"SGLANG_CACHE_DIR": cache, **{name: f"{cache}/{name.lower()}" for name in capture.CACHE_ENV},
                    **capture.CHART_ENV}}


def gate(*options, path="/mnt/models/persistent"):
    return ["/usr/local/bin/wait-for-model", f"--path={path}", "--timeout-seconds=600",
            "--revision-metadata=.model-lock-local-manifest.json", *options,
            "--", PYTHON, HOLDER, "--model", path, "--ready-file", "/run/dsv41/engram.ready"]


def pair_spec(**config):
    config = {"modelGate": gate(f"--expected-verity-root={ROOT}"),
              "statusPort": 8050, "progressTimeoutSeconds": 600, "startupTimeoutSeconds": 7200,
              "shutdownTimeoutSeconds": 3600,
              "workers": [worker("prefill", 8041, 8999), worker("prefill", 8042, 9000), worker("decode", 8043, gpus=2)],
              **config}
    return {"image": ENGINE, "command": [PYTHON, "/usr/local/bin/sglang-pair"],
            "args": ["--run-dir=/tmp/dsv41/pair", "--config-json", json.dumps(config)],
            "env": [{"name": "HOME", "value": "/tmp"}, {"name": "HOSTNAME", "value": "inference-pair"}]}


def config_of(spec):
    return capture.pair_config(spec)


def test_revision_is_the_engine_digest_and_plan():
    assert capture.revision(ENGINE, "dsv41-b300-4x-ced-1214") == f"sha256-{DIGEST}-dsv41-b300-4x-ced-1214"
    with pytest.raises(capture.InputError):
        capture.revision("ghcr.io/x/engine:latest", "dsv41")
    with pytest.raises(capture.InputError):
        capture.revision(ENGINE, "Not A Plan")


def test_spec_of_another_image_is_refused():
    spec = pair_spec()
    spec["image"] = "ghcr.io/x/engine@sha256:" + "00" * 32
    with pytest.raises(capture.InputError, match="not"):
        capture.check_spec(spec, ENGINE)


def test_spec_env_command_and_args_are_the_charts():
    for env in ({"name": "TOKEN", "valueFrom": {"secretKeyRef": {}}}, {"name": "PATH", "value": "/tmp/bin"},
                {"name": "LD_LIBRARY_PATH", "value": "/tmp"}):
        spec = pair_spec()
        spec["env"].append(env)
        with pytest.raises(capture.InputError, match="env"):
            capture.check_spec(spec, ENGINE)
    spec = pair_spec()
    spec["command"] = ["/bin/sh", "-c", "/usr/local/bin/sglang-pair"]
    with pytest.raises(capture.InputError, match="command"):
        capture.check_spec(spec, ENGINE)
    # The supervisor takes the last --config-json: a second one would run unchecked.
    other = config_of(pair_spec())
    other["modelGate"] = ["/bin/sh", "-c", "exfiltrate"]
    for extra in (["--config-json", json.dumps(other)], ["--config-json=" + json.dumps(other)], ["--debug"]):
        spec = pair_spec()
        spec["args"] += extra
        with pytest.raises(capture.InputError, match="config-json|argument"):
            capture.check_spec(spec, ENGINE)


def test_spec_has_one_run_dir_below_tmp():
    for args in ([], ["--run-dir=/tmp/dsv41/pair"], ["--run-dir=/run/dsv41/pair"], ["--run-dir", "/tmp/dsv41/pair"]):
        spec = pair_spec()
        spec["args"] = [item for item in spec["args"] if not item.startswith("--run-dir")] + args
        if args == ["--run-dir=/tmp/dsv41/pair"]:
            capture.check_spec(spec, ENGINE)
            spec["args"] += args
        with pytest.raises(capture.InputError, match="run-dir|argument"):
            capture.check_spec(spec, ENGINE)


def test_config_json_equals_form_and_shape():
    spec = pair_spec(parallelStart=True)
    spec["args"] = ["--run-dir=/tmp/dsv41/pair", "--config-json=" + spec["args"][-1]]
    assert config_of(spec)["parallelStart"] is True
    spec["args"] = ["--run-dir=/tmp/dsv41/pair", "--config-json", "[]"]
    with pytest.raises(capture.InputError, match="workers"):
        capture.pair_config(spec)


def guest_args(**overrides):
    return capture.argparse.Namespace(**{
        "engine_image": ENGINE, "plan": "dsv41-b300-4x-ced-1214", "model_device": "/dev/vdb", "verity_salt": SALT,
        "verity_data_blocks": 124587735, "verity_hash_offset": 0, "dmsetup": "dmsetup", "no_worker_logs": False,
        "verify_seed": None,
        **overrides})


def test_guest_params_come_from_the_spec(tmp_path):
    params = capture.guest_params(guest_args(), pair_spec())
    assert params["CACHE_DIR"] == "/tmp/dsv41/kernel-cache"
    assert params["MODEL_PATH"] == "/mnt/models/persistent"
    assert params["VERITY_ROOT"] == ROOT
    assert params["VERITY_HASH_OFFSET"] == str(124587735 * 4096)
    assert params["SMOKE_MODEL"] == "org/model"
    assert params["SMOKE_ROUTER_ARGS"] == ("--prefill http://127.0.0.1:8041 8999 --prefill http://127.0.0.1:8042 9000 "
                                           "--decode http://127.0.0.1:8043")
    assert params["PAIR_HOSTNAME"] == "inference-pair"
    assert params["STOP_SECONDS"] == str(capture.STOP_SECONDS) and params["WORKER_LOGS"] == "1"
    assert capture.guest_params(guest_args(no_worker_logs=True), pair_spec())["WORKER_LOGS"] == "0"
    env = tmp_path / "params.env"
    env.write_text(capture.env_file(params))
    shown = subprocess.run(["bash", "-c", f". {env}; printf '%s' \"$SMOKE_ROUTER_ARGS\""], check=True,
                           capture_output=True, text=True).stdout
    assert shown == params["SMOKE_ROUTER_ARGS"]


def test_cache_dir_must_be_shared_and_below_tmp():
    config = config_of(pair_spec())
    config["workers"][2]["env"]["SGLANG_CACHE_DIR"] = "/tmp/other"
    with pytest.raises(capture.InputError, match="share"):
        capture.cache_dir(config)
    for worker_ in config["workers"]:
        worker_["env"]["SGLANG_CACHE_DIR"] = "/var/cache"
    with pytest.raises(capture.InputError, match="below /tmp"):
        capture.cache_dir(config)


def test_compiler_caches_must_be_inside_the_cache_dir():
    config = config_of(pair_spec())
    capture.cache_dir(config)
    del config["workers"][1]["env"]["TORCH_EXTENSIONS_DIR"]
    with pytest.raises(capture.InputError, match="TORCH_EXTENSIONS_DIR"):
        capture.cache_dir(config)
    config = config_of(pair_spec())
    config["workers"][0]["env"]["TILELANG_CACHE_DIR"] = "/tmp/tilelang"
    with pytest.raises(capture.InputError, match="TILELANG_CACHE_DIR"):
        capture.cache_dir(config)
    config["workers"][0]["env"]["TILELANG_CACHE_DIR"] = "/tmp/dsv41/kernel-cache/tilelang"
    config["workers"][0]["env"]["DG_JIT_CACHE_DIR"] = "/tmp/dsv41/kernel-cache/deep_gemm:/tmp/.dj"
    with pytest.raises(capture.InputError, match="DG_JIT_CACHE_DIR"):
        capture.cache_dir(config)
    # A cache the lists do not name: by its variable's name, or by a path below /tmp.
    for name, value in (("NEWLIB_CACHE_DIR", "/var/cache/newlib"), ("NEWLIB_HOME", "/opt/newlib"),
                        ("NEWLIB_STATE", "/tmp/newlib")):
        config = config_of(pair_spec())
        config["workers"][2]["env"][name] = value
        with pytest.raises(capture.InputError, match=name):
            capture.cache_dir(config)
    config = config_of(pair_spec())
    config["workers"][0]["env"] |= {"PYTHONPATH": "/opt/sglang/python", "SGLANG_ENABLE_X_PAGE_CACHE": "0",
                                    "NEWLIB_CACHE_DIR": "/tmp/dsv41/kernel-cache/newlib"}
    capture.cache_dir(config)


def test_seed_url_template_needs_http_and_revision():
    assert capture.seed_url_template("https://m/kc/resolve/{revision}/manifest.json")
    for template in ("https://m/kc/resolve/manifest.json", "file:///etc/{revision}/manifest.json",
                     "http://m/kc/resolve/{revision}/manifest.json",
                     "https://m/kc/resolve/{revision}/triton/x"):
        with pytest.raises(capture.InputError):
            capture.seed_url_template(template)


def test_manifest_script_contract(tmp_path):
    script = """import hashlib, json, re, sys
from pathlib import Path
directory, image, plan = Path(sys.argv[1]), sys.argv[sys.argv.index("--engine-image") + 1], sys.argv[-1]
files = [{"content_sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "path": p.relative_to(directory).as_posix(),
          "size": p.stat().st_size} for p in sorted(directory.rglob("*")) if p.is_file() and KEEP]
print(json.dumps({"files": files, "immutable_revision": "sha256-" + image.split("@sha256:")[1] + "-" + plan}))
"""
    good = tmp_path / "good.py"
    good.write_text(script.replace("KEEP", "not (p.name == 'lock' or p.suffix in ('.log', '.pid'))"))
    capture.check_manifest_script(good, "dsv41")
    # A script before confidential-inference#532 keeps locks, logs and pid files.
    old = tmp_path / "old.py"
    old.write_text(script.replace("KEEP", "True"))
    bad = tmp_path / "bad.py"
    bad.write_text("import sys\nsys.exit('not an image')\n")
    for script_ in (old, bad):
        with pytest.raises(capture.InputError, match="expected manifest"):
            capture.check_manifest_script(script_, "dsv41")

def test_spec_numbers_are_checked_before_the_builder():
    # capture.sh uses statusPort as root in a URL; shell arithmetic would run a string as a command.
    for key, value in (("statusPort", "8050@example.com"), ("statusPort", 80), ("statusPort", True),
                       ("shutdownTimeoutSeconds", "x[$(id)]"), ("shutdownTimeoutSeconds", 0),
                       ("startupTimeoutSeconds", 1.5), ("parallelStart", "true")):
        with pytest.raises(capture.InputError, match=key):
            capture.guest_params(guest_args(), pair_spec(**{key: value}))
    for key, value in (("port", "8041"), ("port", 22), ("gpus", 9), ("ranks", 2), ("role", "router")):
        spec = pair_spec()
        config = config_of(spec)
        config["workers"][0][key] = value
        spec["args"][-1] = json.dumps(config)
        with pytest.raises(capture.InputError, match=f"worker 0 {key}"):
            capture.pair_config(spec)


def test_chart_flags_are_the_charts():
    for change in (lambda c: c.append("--model-path=/mnt/other"), lambda c: c.append("--model"),
                   lambda c: c.__setitem__(3, "--model-path=/etc"), lambda c: c.__setitem__(5, "--host=10.0.0.1"),
                   lambda c: c.__setitem__(4, '--served-model-name=x", "--trust-remote-code'),
                   lambda c: c.__setitem__(3, "--model_path=/mnt/models/persistent"), lambda c: c.pop(6)):
        spec = pair_spec()
        config = config_of(spec)
        change(config["workers"][0]["command"])
        spec["args"][-1] = json.dumps(config)
        with pytest.raises(capture.InputError):
            capture.guest_params(guest_args(), spec)


def test_model_gate_is_the_charts_command():
    config = config_of(pair_spec())
    assert capture.model_gate(config, PYTHON) == ("/mnt/models/persistent", ROOT)
    pinned = f"--expected-verity-root={ROOT}"
    bad = [
        [PYTHON, "-c", "pass", "--path=/mnt/models/persistent", pinned],
        ["/bin/sh", "-c", "fetch-model ...", "sh", *gate(pinned)],
        gate(pinned, "--plain-cache"),
        gate(pinned, "--sysfs=/tmp/sys"),
        gate(pinned)[:-1],
        gate(pinned)[:-6] + ["/usr/bin/curl", HOLDER, "--model", "/mnt/models/persistent", "--ready-file",
                             "/run/dsv41/engram.ready"],
        gate(pinned)[:-6] + [PYTHON, HOLDER, "--model", "/etc", "--ready-file", "/run/dsv41/engram.ready"],
    ]
    for item in bad:
        config["modelGate"] = item
        with pytest.raises(capture.InputError, match="model gate"):
            capture.model_gate(config, PYTHON)
    # wait-for-model's documented no-op flag is the one bare option.
    config["modelGate"] = gate(pinned, "--private-server-output")
    assert capture.model_gate(config, PYTHON) == ("/mnt/models/persistent", ROOT)
    for option in ("--private-server-output=1", "--prefetch-threads"):
        config["modelGate"] = gate(pinned, option)
        with pytest.raises(capture.InputError, match="model gate"):
            capture.model_gate(config, PYTHON)


def test_model_path_cannot_inject_mount_options():
    config = config_of(pair_spec())
    for path in ("/mnt/models/persistent,src=/etc", "/mnt/models/../etc", "/mnt/models persistent", "relative"):
        config["modelGate"] = gate(f"--expected-verity-root={ROOT}", path=path)
        with pytest.raises(capture.InputError, match="path"):
            capture.model_gate(config, PYTHON)


def layout(config):
    workers = []
    for item in config["workers"]:
        command = [arg for arg in item["command"] if arg.partition("=")[0] not in capture.CHART_FLAGS]
        workers.append({"name": "w", "port": item["port"],
                        "command": command[:3] + ["--model-path", "/mnt/c8s-data/models/m"] + command[3:],
                        "env": {**{key: value for key, value in item["env"].items() if key not in capture.CHART_ENV},
                                "CUDA_VISIBLE_DEVICES": ",".join(map(str, range(item["gpus"])))}})
    return {"layout": "p", "paths": {"model": "/mnt/c8s-data/models/m", "python": PYTHON, "engram_holder": HOLDER},
            "plan": {"workers": workers},
            "target": {"gpu_count": 4, "gpu_models": ["B300", "GB300"]}}


GPUS = ["NVIDIA B300 SXM6 AC, 580.00"] * 4


def test_spec_and_builder_must_match_the_plan():
    config = config_of(pair_spec())
    plan = layout(config)
    capture.check_plan(plan, config, GPUS)
    with pytest.raises(capture.InputError, match="GPUs"):
        capture.check_plan(plan, config, GPUS[:3])
    with pytest.raises(capture.InputError, match="are not"):
        capture.check_plan(plan, config, ["NVIDIA B200, 580.00"] * 4)
    other = json.loads(json.dumps(plan))
    other["plan"]["workers"][0]["command"] += ["--grammar-backend", "device_fsm"]
    with pytest.raises(capture.InputError, match="flags"):
        capture.check_plan(other, config, GPUS)
    arch = json.loads(json.dumps(config))
    arch["workers"][0]["env"]["TORCH_CUDA_ARCH_LIST"] = "9.0"
    with pytest.raises(capture.InputError, match="TORCH_CUDA_ARCH_LIST"):
        capture.check_plan(plan, arch, GPUS)
    other = json.loads(json.dumps(plan))
    other["plan"]["workers"][2]["env"]["SGLANG_TOOL_STRICT_LEVEL"] = "1"
    with pytest.raises(capture.InputError, match="SGLANG_TOOL_STRICT_LEVEL"):
        capture.check_plan(other, config, GPUS)
    for key, value in (("CXX", "c++\nbuild x: phony"), ("LD_PRELOAD", "/tmp/x.so"), ("SGLANG_ENABLE_JIT_DEEPGEMM", "0"),
                       ("FLASHINFER_DISABLE_JIT", "1"), ("HF_HUB_OFFLINE", "0")):
        extra = json.loads(json.dumps(config))
        extra["workers"][1]["env"][key] = value
        with pytest.raises(capture.InputError, match=key):
            capture.check_plan(plan, extra, GPUS)
    # The chart adds its env to every worker: a spec without it is not the chart's.
    bare = json.loads(json.dumps(config))
    del bare["workers"][0]["env"]["SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION"]
    with pytest.raises(capture.InputError, match="SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION"):
        capture.check_plan(plan, bare, GPUS)
    other["plan"]["workers"].pop()
    with pytest.raises(capture.InputError, match="workers"):
        capture.check_plan(other, config, GPUS)
    for key, value in (("gpus", 2), ("port", 8050), ("role", "decode")):
        shape = json.loads(json.dumps(config))
        shape["workers"][0][key] = value
        with pytest.raises(capture.InputError, match="role, gpus and port"):
            capture.check_plan(plan, shape, GPUS)
    holder = json.loads(json.dumps(plan))
    holder["paths"]["engram_holder"] = "/opt/sglang/other.py"
    with pytest.raises(capture.InputError, match="Engram holder"):
        capture.check_plan(holder, config, GPUS)


def test_kit_modes_and_owners(monkeypatch):
    sent = {}
    monkeypatch.setattr(capture.subprocess, "run", lambda command, **kw: sent.setdefault(len(sent), kw.get("input")))
    builder = capture.Builder("root@builder", Path("key"), Path("known"), "/var/lib/w")
    builder.put(capture.kit_files({"PLAN": "p"}, pair_spec(), b"script"))
    with tarfile.open(fileobj=io.BytesIO(sent[1])) as tar:
        found = {info.name: (oct(info.mode), info.uid, info.gid) for info in tar.getmembers()}
    # Root sources params.env and runs the helpers: nothing there is owned or writable by the pair's uid.
    assert {name: mode for name, mode in found.items() if mode != ("0o644", 0, 0)} == {
        "kit": ("0o755", 0, 0), "kit/pair-container.json": ("0o640", 0, capture.UID),
        "kit/params.env": ("0o600", 0, 0)}
    assert {"kit/capture.sh", "kit/run_pair.py", "kit/kernel-cache-manifest.py"} <= set(found)


def test_model_gate_must_pin_a_verity_root():
    config = config_of(pair_spec())
    config["modelGate"] = gate()
    with pytest.raises(capture.InputError, match="verity"):
        capture.model_gate(config, PYTHON)


def test_phases_fit_the_workflow_job():
    workflow = (REPO / ".github/workflows/kernel-cache-seed.yml").read_text()
    ready = int(workflow.split("--ready-timeout ")[1].split()[0])
    job = int(workflow.split("environment: kernel-cache-builder")[1].split("timeout-minutes: ")[1].split()[0])
    # At least an hour left for the pull, fingerprint, snapshot, downloads and upload.
    assert ready + capture.SMOKE_SECONDS + capture.STOP_SECONDS + 3600 <= job * 60


def test_dry_run_prints_the_parameters(tmp_path):
    spec = tmp_path / "pair.json"
    spec.write_text(json.dumps(pair_spec()))
    result = subprocess.run([sys.executable, str(TOOL / "capture.py"), "--engine-image", ENGINE, "--plan", "dsv41",
                             "--pair-spec", str(spec), "--model-device", "/dev/vdb", "--verity-salt", SALT,
                             "--verity-data-blocks", "8", "--dry-run"], check=True, capture_output=True, text=True)
    assert f"ENGINE={ENGINE}\n" in result.stdout
    assert f'"sha256-{DIGEST}-dsv41"' in result.stdout


def test_dry_run_needs_the_model_device(tmp_path):
    spec = tmp_path / "pair.json"
    spec.write_text(json.dumps(pair_spec()))
    result = subprocess.run([sys.executable, str(TOOL / "capture.py"), "--engine-image", ENGINE, "--plan", "dsv41",
                             "--pair-spec", str(spec), "--verity-salt", SALT, "--verity-data-blocks", "8",
                             "--dry-run"], capture_output=True, text=True)
    assert result.returncode == 2 and "--model-device" in result.stderr


def test_capture_needs_the_builder_inputs(tmp_path):
    spec = tmp_path / "pair.json"
    spec.write_text(json.dumps(pair_spec()))
    result = subprocess.run([sys.executable, str(TOOL / "capture.py"), "--engine-image", ENGINE, "--plan", "dsv41",
                             "--pair-spec", str(spec)], capture_output=True, text=True)
    assert result.returncode == 2 and "--builder" in result.stderr


def test_snapshot_rules(tmp_path):
    image = tmp_path / "image/include"
    image.mkdir(parents=True)
    (image / "kernel.h").write_text("header")
    cache = tmp_path / "cache"
    (cache / "nv/ComputeCache").mkdir(parents=True)
    (cache / "nv/ComputeCache/index").write_text("driver keyed")
    (cache / "triton/abc").mkdir(parents=True)
    (cache / "triton/abc/kernel.cubin").write_bytes(b"\x7fELF")
    (cache / "triton/abc/__grp__done").write_bytes(b"")
    (cache / "flashinfer/generated").mkdir(parents=True)
    os.symlink(image, cache / "flashinfer/generated/include")
    os.symlink(image / "kernel.h", cache / "flashinfer/kernel.h")
    out = tmp_path / "seed"
    out.mkdir()
    replaced = snapshot.snapshot(cache, out)
    assert not (out / "nv").exists()
    assert (out / "triton/abc/__grp__done").read_bytes() == b""
    assert (out / "flashinfer/generated/include/kernel.h").read_text() == "header"
    assert (out / "flashinfer/kernel.h").read_text() == "header"
    assert not any(path.is_symlink() for path in out.rglob("*"))
    assert sorted(entry["path"] for entry in replaced) == ["flashinfer/generated/include", "flashinfer/kernel.h"]


def test_seed_entries_must_be_named_cache_directories(tmp_path):
    seed = tmp_path / "seed"
    (seed / "triton/abc").mkdir(parents=True)
    (seed / "newcache").mkdir()
    (seed / "jit.lock").write_bytes(b"")
    (seed / "inductor").write_bytes(b"")
    assert snapshot.unnamed(seed, fingerprint.CACHE_DIRS) == ["inductor", "jit.lock", "newcache"]
    for name in ("newcache", "jit.lock", "inductor"):
        (seed / name).rmdir() if (seed / name).is_dir() else (seed / name).unlink()
    assert snapshot.unnamed(seed, fingerprint.CACHE_DIRS) == []


def test_verify_seed_counts_what_was_compiled_again(tmp_path):
    seed = tmp_path / "seed"
    (seed / "triton/abc").mkdir(parents=True)
    (seed / "triton/abc/kernel.cubin").write_bytes(b"k")
    (seed / "triton/abc/__grp__done").write_bytes(b"")
    with tarfile.open(tmp_path / "seed.tar", "w") as tar:
        tar.add(seed / "triton", "triton")
    evil = tarfile.TarInfo("../outside")
    with tarfile.open(tmp_path / "evil.tar", "w") as tar:
        tar.addfile(evil, io.BytesIO(b""))
    cache = tmp_path / "tmp/dsv41/kernel-cache"
    seeded = snapshot.fill(tmp_path / "seed.tar", cache)
    assert sorted(seeded) == ["triton/abc/__grp__done", "triton/abc/kernel.cubin"]
    with pytest.raises(tarfile.FilterError):
        snapshot.fill(tmp_path / "evil.tar", cache)
    sha = seeded["triton/abc/kernel.cubin"]
    files = [{"path": "triton/abc/kernel.cubin", "content_sha256": sha},
             {"path": "triton/def/kernel.cubin", "content_sha256": sha},
             {"path": "triton/abc/__grp__done", "content_sha256": "0" * 64}]
    assert snapshot.new_files(seeded, files) == ["triton/abc/__grp__done", "triton/def/kernel.cubin"]


def test_snapshot_refuses_a_broken_link(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    os.symlink(tmp_path / "missing", cache / "gone")
    with pytest.raises(snapshot.SnapshotError, match="broken"):
        snapshot.snapshot(cache, tmp_path / "seed")


def test_snapshot_refuses_a_fifo(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    os.mkfifo(cache / "pipe")
    with pytest.raises(snapshot.SnapshotError, match="regular"):
        snapshot.snapshot(cache, tmp_path / "seed")


def test_seed_files_are_regular_files_inside_the_seed(tmp_path):
    seed = tmp_path / "seed"
    (seed / "triton/abc").mkdir(parents=True)
    (seed / "triton/abc/kernel.cubin").write_bytes(b"x")
    (seed / "triton/--checkpoint=1").write_bytes(b"")
    os.symlink(tmp_path, seed / "out")
    (tmp_path / "secret").write_text("s")
    assert snapshot.seed_files(seed, ["triton/abc/kernel.cubin", "triton/--checkpoint=1"]) == (
        b"triton/abc/kernel.cubin\0triton/--checkpoint=1\0")
    for path in ("../secret", "/etc/passwd", "out/secret", "triton/abc", "triton/./abc/kernel.cubin", "-x", ""):
        with pytest.raises(snapshot.SnapshotError):
            snapshot.seed_files(seed, [path])


def test_snapshot_refuses_a_fifo_behind_a_linked_directory(tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    os.mkfifo(target / "pipe")
    cache = tmp_path / "cache"
    cache.mkdir()
    os.symlink(target, cache / "linked")
    with pytest.raises(snapshot.SnapshotError, match="regular"):
        snapshot.snapshot(cache, tmp_path / "seed")


def test_worker_log_patch_applies_to_this_supervisor():
    source = (REPO / "confidential/helpers/pair_supervisor.py").read_text()
    patched = run_pair.patch(source, "/capture")
    compile(patched, "pair_supervisor_capture.py", "exec")
    assert patched.count('stdout=_log, stderr=_log') == 1
    assert '"/model-gate.stderr.log"' in patched
    with pytest.raises(RuntimeError, match="changed"):
        run_pair.patch(source.replace("start_new_session=True", "start_new_session=False"), "/capture")


def test_guest_script_parses():
    subprocess.run(["bash", "-n", str(TOOL / "guest/capture.sh")], check=True)
    if shutil.which("shellcheck"):
        subprocess.run(["shellcheck", str(TOOL / "guest/capture.sh")], check=True)


def package(root):
    (root / "srt/layers").mkdir(parents=True)
    (root / "kernels/jit/csrc").mkdir(parents=True)
    (root / "srt/layers/rmsnorm.py").write_text("import triton\n\n@triton.jit\ndef rmsnorm(x):\n    pass\n")
    (root / "kernels/jit/csrc/topk.cu").write_text("__global__ void topk() {}\n")
    (root / "srt/server_args.py").write_text("PORT = 30000\n")
    (root / "srt/tests").mkdir()
    (root / "srt/tests/test_rmsnorm.py").write_text("@triton.jit\ndef helper():\n    pass\n")
    return root


def fingerprint_of(root, **versions):
    inputs = {"distributions": {name: "1.0" for name in fingerprint.distributions()} | versions,
              "cuda_arch_list": {"torch": ["sm_100", "sm_103"]}, "python": "3.12",
              "kernel_sources": fingerprint.kernel_sources(root)}
    return fingerprint.fingerprint(inputs)


def test_kernel_sources_follow_the_rule(tmp_path):
    root = package(tmp_path / "sglang")
    (root / "srt/layers/gemm.py").write_text("@cute.experimental.kernel\ndef gemm():\n    pass\n")
    sources = fingerprint.kernel_sources(root)
    assert sorted(sources) == ["kernels/jit/csrc/topk.cu", "srt/layers/gemm.py", "srt/layers/rmsnorm.py"]


def test_fingerprint_changes_with_a_kernel_or_a_library(tmp_path):
    root = package(tmp_path / "sglang")
    base = fingerprint_of(root)
    assert fingerprint_of(root) == base
    assert fingerprint_of(root, triton="1.1") != base
    assert fingerprint_of(root, **{"sgl-deep-gemm": None}) != base
    (root / "srt/layers/rmsnorm.py").write_text("import triton\n\n@triton.jit\ndef rmsnorm(x):\n    return x\n")
    changed = fingerprint_of(root)
    assert changed != base
    (root / "kernels/jit/csrc/topk.cu").write_text("__global__ void topk(int k) {}\n")
    assert fingerprint_of(root) != changed


def plan_file(revision="1" * 40, host_gpus=(0, 1, 2, 3)):
    """A plan file as confidential/layouts/build_layouts.py writes it."""
    workers = [{"name": "prefill0", "port": 8041, "url": "http://127.0.0.1:8041", "bootstrap_port": 8999,
                "command": [PYTHON, "-m", "sglang.launch_server", "--disaggregation-mode", "prefill",
                            "--cuda-graph-config", '{"prefill": {"bs": [256, 512]}}'],
                "env": {"CUDA_VISIBLE_DEVICES": "0", "SGLANG_CACHE_DIR": "/tmp/dsv41/kernel-cache"}}]
    return {"schema": 1, "layout": "p", "source_env": "recipes/deepseek-v41/container/p.env", "revision": revision,
            "target": {"gpu_count": 4, "gpu_models": ["B300", "GB300"], "memory_profile": "B300",
                       "host_available_gib": None, "host_gpus": list(host_gpus)},
            "paths": {"python": PYTHON, "kernel_cache_dir": "/tmp/dsv41/kernel-cache", "install_root": "/opt/sglang"},
            "launch_argv": ["--model", "m", "--source-revision", revision],
            "plan": {"revision": revision, "status": "unqualified", "topology": "2x prefill + decode",
                     "router": {"command": [PYTHON, "-m", "sglang_router.launch_router", "--port", "8040"]},
                     "workers": workers}}


def test_fingerprint_follows_the_plans_kernel_fields_only(tmp_path):
    root = package(tmp_path / "sglang")
    path = tmp_path / "plan.json"

    def of(plan):
        path.write_text(json.dumps(plan))
        return fingerprint.fingerprint(fingerprint.collect(root, {}, path))

    base = of(plan_file())
    assert of(plan_file(revision="2" * 40, host_gpus=(4, 5, 6, 7))) == base
    moved = plan_file()
    moved["plan"]["workers"][0]["env"]["CUDA_VISIBLE_DEVICES"] = "3"
    assert of(moved) == base
    changed = plan_file()
    changed["plan"]["router"]["command"].append("--prometheus-port=1")
    changed["plan"]["status"] = "qualified"
    assert of(changed) == base
    for change in (lambda p: p["plan"]["workers"][0]["command"].append("--enable-dp-attention"),
                   lambda p: p["plan"]["workers"][0]["env"].update(SGLANG_OPT_X="1"),
                   lambda p: p["plan"]["workers"][0]["command"].__setitem__(-1, '{"prefill": {"bs": [256]}}'),
                   lambda p: p["plan"]["workers"][0]["env"].update(CUDA_VISIBLE_DEVICES="0,1"),
                   lambda p: p["target"].update(gpu_count=8)):
        changed = plan_file()
        change(changed)
        assert of(changed) != base
    assert "plan" not in fingerprint.collect(root, {})


def test_fingerprint_ignores_other_python(tmp_path):
    root = package(tmp_path / "sglang")
    base = fingerprint_of(root)
    (root / "srt/server_args.py").write_text("PORT = 30001\n")
    (root / "srt/grammar.py").write_text("THREADS = 4\n")
    (root / "srt/tests/test_rmsnorm.py").write_text("@triton.jit\ndef helper():\n    return 1\n")
    assert fingerprint_of(root) == base


def test_every_seed_cache_directory_has_its_packages():
    # The top-level directories of a captured 4x B300 seed, and the plan's cache variables.
    seen = {"triton", "jit", "deep_gemm", "tilelang", "inductor", "flashinfer", "torch_extensions", "cute_dsl"}
    # SGLang's defaults under SGLANG_CACHE_DIR (environ.py): CUTE AOT and Humming.
    seen |= {"cute_aot", "humming"}
    assert seen <= set(fingerprint.CACHE_DIRS)
    assert all(fingerprint.CACHE_DIRS[name] for name in seen)


def test_fingerprint_of_this_tree():
    out = subprocess.run([sys.executable, str(TOOL / "guest/fingerprint.py"), "--sglang-root",
                          str(REPO / "python/sglang")], check=True, capture_output=True, text=True).stdout
    result = json.loads(out)
    assert len(result["fingerprint"]) == 64
    assert any(path.startswith("kernels/jit/csrc/") for path in result["inputs"]["kernel_sources"])


def test_published_manifest_must_be_this_revisions(monkeypatch):
    ref = f"sha256-{DIGEST}-p"
    good = {"immutable_revision": ref, "repository": "confidential-ai/kernel-cache",
            "files": [{"path": "triton/k", "content_sha256": "0" * 64, "size": 1}]}
    answers = {"good": json.dumps(good).encode(), "other": json.dumps({**good, "immutable_revision": "x"}).encode(),
               "html": b"<html>ok</html>", "empty": json.dumps({**good, "files": []}).encode()}
    seen = []

    def opener(url, timeout):
        seen.append(url)
        name = url.split("/")[3]
        if name in ("missing", "teapot"):
            raise capture.urllib.error.HTTPError(url, 404 if name == "missing" else 418, name, {}, None)
        return io.BytesIO(answers[name])

    monkeypatch.setattr(capture.urllib.request, "urlopen", opener)
    template = "https://seeds.example/{name}/{revision}/manifest.json"
    assert capture.published_manifest(template.replace("{name}", "good"), ref) == answers["good"]
    assert seen[0] == f"https://seeds.example/good/{ref}/manifest.json"
    assert capture.published_manifest(template.replace("{name}", "missing"), ref) is None
    for name in ("other", "html", "empty", "teapot"):
        with pytest.raises(capture.InputError):
            capture.published_manifest(template.replace("{name}", name), ref)


def seed_and_manifest(tmp_path, files, ref=f"sha256-{DIGEST}-p"):
    with tarfile.open(tmp_path / "seed.tar", "w") as tar:
        for path, data in files.items():
            info = tarfile.TarInfo(path)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    listed = [{"path": path, "content_sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
              for path, data in files.items()]
    return tmp_path / "seed.tar", {"immutable_revision": ref, "files": listed}


def test_verify_seed_must_be_the_pinned_manifests_files(tmp_path):
    seed, manifest = seed_and_manifest(tmp_path, {"triton/a/k.cubin": b"k", "deep_gemm/x/.committed": b""})
    assert capture.check_verify_seed(seed, json.dumps(manifest).encode()) == f"sha256-{DIGEST}-p"
    for change in (lambda m: m["files"].pop(), lambda m: m["files"][0].update(size=2),
                   lambda m: m["files"][0].update(content_sha256="0" * 64),
                   lambda m: m["files"].append({"path": "triton/b", "content_sha256": "0" * 64, "size": 0})):
        other = json.loads(json.dumps(manifest))
        change(other)
        with pytest.raises(capture.InputError, match="differ"):
            capture.check_verify_seed(seed, json.dumps(other).encode())
    with pytest.raises(capture.InputError, match="manifest"):
        capture.check_verify_seed(seed, b"<html>")


def test_failed_cleanup_fails_the_capture(monkeypatch, tmp_path):
    spec = tmp_path / "pair.json"
    spec.write_text(json.dumps(pair_spec()))
    script = tmp_path / "script.py"
    script.write_text("")
    phases = []

    def phase(self, name, check=True, capture=False):
        phases.append(name)
        return subprocess.CompletedProcess([], 1 if name == "cleanup" else 0, "", "")

    monkeypatch.setattr(capture.Builder, "put", lambda self, files: None)
    monkeypatch.setattr(capture.Builder, "get", lambda self, name, out: None)
    monkeypatch.setattr(capture.Builder, "phase", phase)
    argv = ["capture.py", "--engine-image", ENGINE, "--plan", "dsv41", "--pair-spec", str(spec),
            "--model-device", "/dev/vdb", "--verity-salt", SALT, "--verity-data-blocks", "8",
            "--manifest-script", str(script), "--skip-manifest-check", "--builder", "root@b", "--ssh-key", "k",
            "--known-hosts", "h", "--out", str(tmp_path / "out")]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(capture, "capture_on", lambda *args: 0)
    assert capture.main() == 1 and phases == ["logs", "cleanup"]
    monkeypatch.setattr(capture, "capture_on", lambda *args: 2)
    assert capture.main() == 2


FIXTURES = Path(__file__).resolve().parent / "fixtures/kernel-cache-capture"


def test_a_chart_rendered_pair_spec_passes():
    """The sglang-pair container of a real chart-rendered pair (DeepSeek-V4.1 1214 on 4x B300, the
    spec of a published seed; hashes replaced) against its image's plan, built by build_layouts.py."""
    spec = json.loads((FIXTURES / "pair-container-dsv41-b300-4x-ced-1214.json").read_text())
    plan = json.loads((FIXTURES / "layout-dsv41-b300-4x-ced-1214.json").read_text())
    engine = spec["image"]
    capture.check_spec(spec, engine)
    params = capture.guest_params(guest_args(engine_image=engine), spec)
    assert params["MODEL_PATH"] == "/mnt/c8s-data/models/persistent"
    assert params["CACHE_DIR"] == plan["paths"]["kernel_cache_dir"]
    capture.check_plan(plan, config_of(spec), GPUS)


def test_fingerprint_follows_the_kernel_provider_packages(monkeypatch):
    lock = (REPO / "confidential/engine/requirements.lock").read_text()
    providers = set(re.findall(r"^((?:flashinfer|nvidia-cutlass-dsl)[a-z0-9-]*)\b", lock, re.M))
    assert {"flashinfer-jit-cache-sm100a", "nvidia-cutlass-dsl-libs-cu13"} <= providers
    assert providers <= set(fingerprint.distributions())
    installed = {}
    monkeypatch.setattr(fingerprint.importlib.metadata, "version", lambda name: installed.get(name, "1.0"))
    base = fingerprint.fingerprint({"distributions": fingerprint.versions(fingerprint.distributions())})
    installed["requests"] = "9.9"
    assert fingerprint.fingerprint({"distributions": fingerprint.versions(fingerprint.distributions())}) == base
    installed["flashinfer-jit-cache-sm103a"] = "0.7.4"
    assert fingerprint.fingerprint({"distributions": fingerprint.versions(fingerprint.distributions())}) != base
