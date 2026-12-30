#!/usr/bin/env python3
"""The kernel fingerprint of an engine image: a hash of what produces the kernels in its cache.

    fingerprint.py [--sglang-root <dir>] [--layout <plan file>] > fingerprint.json

Runs inside the engine image (no GPU, no network). A seed keyed by this
fingerprint (revision sha256-<fingerprint>-<plan>) stays valid across image
changes that compile no kernel differently: the supervisor, the model gate,
fetch-model, the grammar or HTTP code. The output is
{"fingerprint": <64 hex>, "inputs": {...}}; diff the inputs of two images to
see why their fingerprints differ.

The inputs, as canonical JSON (sorted keys, no spaces):

- "distributions": the version of each package in CACHE_DIRS, the compilers
  and autotuners whose output or tuning results land in the seed, or null when
  it is not installed. Autotune results are reused only with the exact versions
  that tuned them.
- "cuda_arch_list": the GPU architectures that torch is built for, and the
  arch-list variables of the environment that the compilers read.
- "python": the interpreter's major.minor (inductor and Triton caches are per
  interpreter).
- "toolchain": the version line of the system c++ and of the image's CUDA
  toolkit nvcc (TOOLCHAIN), or null when missing; the CUDA wheels (nvcc,
  runtime, NVRTC, nvJitLink) are in "distributions".
- "kernel_sources": the SHA-256 of every kernel source file in the sglang
  package, by path. A kernel source file is (1) a C, C++ or CUDA file
  (KERNEL_SUFFIXES), anywhere in the package, compiled ahead of time or at run
  time, or (2) a Python file whose text matches KERNEL_PATTERN: it defines a
  Triton, TileLang or CuTe DSL kernel or calls torch.compile. Other Python
  files do not change the fingerprint.
- "plan": with --layout, the fields of the launch plan file that decide what
  is compiled (PLAN_FIELDS, plan_inputs): each worker's command (flags, CUDA
  graph shapes) and env (with CUDA_VISIBLE_DEVICES, host GPU indices, as
  its count), the GPU count and models, and the kernel cache
  directory. The plan's name is the other half of the revision; a plan
  changed in these fields under the same name gets a new fingerprint. The
  plan's provenance and descriptions are left out: the source revision (top
  level, plan.revision and the --source-revision in launch_argv), source_env,
  launch_argv (the launcher's input; the worker commands are its output),
  target.host_gpus and host_available_gib, the router, which compiles no
  kernel, and the plan's memory, status, topology and collectives notes.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

CUTLASS_DSL = ["nvidia-cutlass-dsl", "nvidia-cutlass-dsl-libs-base", "nvidia-cutlass-dsl-libs-core",
               "nvidia-cutlass-dsl-libs-cu12", "nvidia-cutlass-dsl-libs-cu13"]
# Top-level directories of a seed (the plan's kernel cache directory) and the
# packages that write them. A capture fails on a directory missing here
# (capture.sh snapshot), so a new cache is added before it is trusted.
CACHE_DIRS = {
    "triton": ["triton"],
    "inductor": ["torch"],
    "torch_extensions": ["torch"],
    # The jit-cache index package and its per-architecture providers, which hold the prebuilt kernels.
    "flashinfer": ["flashinfer-python", "flashinfer-cubin", "flashinfer-jit-cache", "flashinfer-jit-cache-sm100a",
                   "flashinfer-jit-cache-sm103a"],
    "deep_gemm": ["sgl-deep-gemm"],
    "tilelang": ["tilelang", "apache-tvm-ffi"],
    # nvidia-cutlass-dsl is a shim; its libs-* providers hold the compiler.
    "cute_dsl": [*CUTLASS_DSL, "quack-kernels"],
    # SGLANG_CUTE_AOT_CACHE_DIR's default, <SGLANG_CACHE_DIR>/cute_aot.
    "cute_aot": [*CUTLASS_DSL, "quack-kernels"],
    # HUMMING_CACHE_DIR and HUMMING_TMP_DIR's defaults, <SGLANG_CACHE_DIR>/humming/{cache,tmp}.
    "humming": ["humming-kernels"],
    # SGLANG_JIT_CACHE_DIR: the in-tree C++/CUDA kernels (kernel_sources), built by nvcc.
    "jit": ["nvidia-cuda-nvcc", "cuda-python", "nvidia-cuda-runtime", "nvidia-cuda-nvrtc", "nvidia-nvjitlink"],
}
ARCH_VARIABLES = ("TORCH_CUDA_ARCH_LIST", "FLASHINFER_CUDA_ARCH_LIST", "CUDA_ARCH_LIST")
# The system compilers (torch extensions use c++, the image's CUDA toolkit nvcc where no wheel's is used).
TOOLCHAIN = {"c++": ["c++", "--version"], "nvcc": ["/usr/local/cuda/bin/nvcc", "--version"]}
KERNEL_SUFFIXES = {".cu", ".cuh", ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".inl"}
KERNEL_PATTERN = re.compile(
    rb"@triton\.(?:jit|autotune|heuristics)\b|@tilelang\.jit\b|@T\.(?:prim_func|macro)\b|"
    rb"@cute\.(?:experimental\.)?(?:jit|kernel)\b|\btorch\.compile\(|@torch\.compile\b"
)
SKIPPED_PARTS = {"__pycache__", "test", "tests", "benchmark"}
# The plan file fields that decide what is compiled (module docstring, "plan").
PLAN_FIELDS = {"workers": ("command", "env"), "target": ("gpu_count", "gpu_models"), "paths": ("kernel_cache_dir",)}


def distributions() -> list[str]:
    return sorted({name for names in CACHE_DIRS.values() for name in names})


def versions(names: list[str]) -> dict[str, str | None]:
    found = {}
    for name in names:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    return found


def arch_list(environ: dict[str, str]) -> dict[str, object]:
    try:
        import torch  # noqa: PLC0415 - only inside the engine image
        torch_arches = sorted(torch.cuda.get_arch_list())
    except ImportError:
        torch_arches = None
    return {"torch": torch_arches, **{name: environ.get(name) for name in ARCH_VARIABLES}}


def toolchain() -> dict[str, str | None]:
    """The first version line of each system compiler that builds JIT kernels and extensions."""
    found = {}
    for name, command in TOOLCHAIN.items():
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=60)
            lines = [line for line in result.stdout.splitlines() if line.strip()]
            found[name] = lines[0 if name == "c++" else -1] if result.returncode == 0 and lines else None
        except OSError:
            found[name] = None
    return found


def is_kernel_source(path: Path) -> bool:
    if path.suffix in KERNEL_SUFFIXES:
        return True
    return path.suffix == ".py" and KERNEL_PATTERN.search(path.read_bytes()) is not None


def kernel_sources(root: Path) -> dict[str, str]:
    sources = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if not path.is_file() or path.is_symlink() or SKIPPED_PARTS.intersection(relative.parts):
            continue
        if is_kernel_source(path):
            sources[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    if not sources:
        raise SystemExit(f"fingerprint: no kernel source under {root}")
    return sources


def fingerprint(inputs: dict) -> str:
    return hashlib.sha256(json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def without_devices(env: dict[str, str]) -> dict[str, str]:
    devices = env.get("CUDA_VISIBLE_DEVICES")
    return {key: value for key, value in env.items() if key != "CUDA_VISIBLE_DEVICES"} | (
        {"gpus": str(len(devices.split(",")))} if devices is not None else {})


def plan_inputs(layout: dict) -> dict:
    """The PLAN_FIELDS of a plan file (confidential/layouts/build_layouts.py)."""
    worker_fields = PLAN_FIELDS["workers"]
    return {
        # CUDA_VISIBLE_DEVICES holds host GPU indices: only its count decides what is compiled.
        "workers": [{key: without_devices(worker[key]) if key == "env" else worker[key] for key in worker_fields}
                    for worker in layout["plan"]["workers"]],
        "target": {key: layout["target"][key] for key in PLAN_FIELDS["target"]},
        "paths": {key: layout["paths"][key] for key in PLAN_FIELDS["paths"]},
    }


def collect(root: Path, environ: dict[str, str], layout: Path | None = None) -> dict:
    inputs = {
        "distributions": versions(distributions()),
        "cuda_arch_list": arch_list(environ),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "toolchain": toolchain(),
        "kernel_sources": kernel_sources(root),
    }
    if layout is not None:
        inputs["plan"] = plan_inputs(json.loads(layout.read_text()))
    return inputs


def sglang_root() -> Path:
    spec = importlib.util.find_spec("sglang")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("fingerprint: sglang is not importable; pass --sglang-root")
    return Path(next(iter(spec.submodule_search_locations)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sglang-root", type=Path, help="the sglang package directory (default: the importable one)")
    parser.add_argument("--layout", type=Path, help="the launch plan file, /opt/sglang/layouts/<plan>.json")
    args = parser.parse_args()
    inputs = collect(args.sglang_root or sglang_root(), dict(os.environ), args.layout)
    json.dump({"fingerprint": fingerprint(inputs), "inputs": inputs}, sys.stdout, indent=1, sort_keys=True)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
