"""tools/kernel-cache-capture: inputs, guest parameters, snapshot rules and the supervisor patch
(python3 -m pytest confidential/tests/tools)."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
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


def worker(mode, port, bootstrap=None):
    command = ["/opt/dsv41/bin/python", "-m", "sglang.launch_server", "--served-model-name=org/model",
               "--disaggregation-mode", mode, "--port", str(port)]
    if bootstrap:
        command += ["--disaggregation-bootstrap-port", str(bootstrap)]
    return {"command": command, "env": {"SGLANG_CACHE_DIR": "/tmp/dsv41/kernel-cache"}}


def pair_spec(**config):
    config = {"modelGate": ["/usr/local/bin/wait-for-model", "--path=/mnt/models/persistent",
                            f"--expected-verity-root={ROOT}", "--", "true"],
              "statusPort": 8050, "shutdownTimeoutSeconds": 3600,
              "workers": [worker("prefill", 8041, 8999), worker("prefill", 8042, 9000), worker("decode", 8043)],
              **config}
    return {"image": ENGINE, "command": ["/opt/dsv41/bin/python", "/usr/local/bin/sglang-pair"],
            "args": ["--run-dir=/tmp/dsv41/pair", "--config-json", json.dumps(config)],
            "env": [{"name": "HOME", "value": "/tmp"}, {"name": "HOSTNAME", "value": "inference-pair"}]}


def config_of(spec):
    return capture.pair_config(spec)[0]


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
        capture.effective_spec(spec, ENGINE, True)


def test_unresolved_env_is_refused():
    spec = pair_spec()
    spec["env"].append({"name": "TOKEN", "valueFrom": {"secretKeyRef": {}}})
    with pytest.raises(capture.InputError, match="resolved"):
        capture.effective_spec(spec, ENGINE, None)


def test_parallel_start_is_the_only_change_and_is_recorded():
    spec = pair_spec(parallelStart=False)
    out, differences = capture.effective_spec(spec, ENGINE, True)
    assert config_of(out)["parallelStart"] is True
    assert differences == ["parallelStart set to true"]
    assert {**config_of(out), "parallelStart": False} == config_of(spec)
    assert out["command"] == spec["command"] and out["env"] == spec["env"]
    same, none = capture.effective_spec(spec, ENGINE, None)
    assert config_of(same) == config_of(spec) and none == []


def test_guest_params_come_from_the_spec(tmp_path):
    args = capture.argparse.Namespace(engine_image=ENGINE, plan="dsv41-b300-4x-ced-1214", model_device="/dev/vdb",
                                      verity_salt=SALT, verity_data_blocks=124587735, verity_hash_offset=0,
                                      dmsetup="dmsetup")
    params = capture.guest_params(args, pair_spec())
    assert params["CACHE_DIR"] == "/tmp/dsv41/kernel-cache"
    assert params["MODEL_PATH"] == "/mnt/models/persistent"
    assert params["VERITY_ROOT"] == ROOT
    assert params["VERITY_HASH_OFFSET"] == str(124587735 * 4096)
    assert params["SMOKE_MODEL"] == "org/model"
    assert params["SMOKE_ROUTER_ARGS"] == ("--prefill http://127.0.0.1:8041 8999 --prefill http://127.0.0.1:8042 9000 "
                                           "--decode http://127.0.0.1:8043")
    assert params["PAIR_HOSTNAME"] == "inference-pair"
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


def test_model_gate_must_pin_a_verity_root():
    config = config_of(pair_spec())
    config["modelGate"] = ["/usr/local/bin/wait-for-model", "--path=/mnt/models/persistent"]
    with pytest.raises(capture.InputError, match="verity"):
        capture.model_gate(config)


def test_dry_run_prints_the_parameters(tmp_path):
    spec = tmp_path / "pair.json"
    spec.write_text(json.dumps(pair_spec()))
    result = subprocess.run([sys.executable, str(TOOL / "capture.py"), "--engine-image", ENGINE, "--plan", "dsv41",
                             "--pair-spec", str(spec), "--model-device", "/dev/vdb", "--verity-salt", SALT,
                             "--verity-data-blocks", "8", "--dry-run"], check=True, capture_output=True, text=True)
    assert f"ENGINE={ENGINE}\n" in result.stdout
    assert '"sha256-<kernel fingerprint>-dsv41"' in result.stdout
    assert '"parallelStart set to true"' in result.stdout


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
    sources = fingerprint.kernel_sources(package(tmp_path / "sglang"))
    assert sorted(sources) == ["kernels/jit/csrc/topk.cu", "srt/layers/rmsnorm.py"]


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
    assert seen <= set(fingerprint.CACHE_DIRS)
    assert all(fingerprint.CACHE_DIRS[name] for name in seen)


def test_fingerprint_of_this_tree():
    out = subprocess.run([sys.executable, str(TOOL / "guest/fingerprint.py"), "--sglang-root",
                          str(REPO / "python/sglang")], check=True, capture_output=True, text=True).stdout
    result = json.loads(out)
    assert len(result["fingerprint"]) == 64
    assert any(path.startswith("kernels/jit/csrc/") for path in result["inputs"]["kernel_sources"])


def test_seed_exists_reads_the_status(monkeypatch):
    seen = []

    class Answer:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def opener(request, timeout):
        seen.append(request.full_url)
        if "missing" in request.full_url:
            raise capture.urllib.error.HTTPError(request.full_url, 404, "not found", {}, None)
        return Answer()

    monkeypatch.setattr(capture.urllib.request, "urlopen", opener)
    assert capture.seed_exists("https://seeds.example/{revision}.json", "sha256-aa-p") is True
    assert capture.seed_exists("https://seeds.example/missing/{revision}.json", "sha256-aa-p") is False
    assert seen[0] == "https://seeds.example/sha256-aa-p.json"
