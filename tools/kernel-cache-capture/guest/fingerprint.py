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
- "kernel_sources": the SHA-256 of every kernel source file in the sglang
  package, by path. A kernel source file is (1) a C, C++ or CUDA file
  (KERNEL_SUFFIXES), anywhere in the package, compiled ahead of time or at run
  time, or (2) a Python file whose text matches KERNEL_PATTERN: it defines a
  Triton, TileLang or CuTe DSL kernel or calls torch.compile. Other Python
  files do not change the fingerprint.
- "layout": with --layout, the SHA-256 of the launch plan file. The plan's
  name is the other half of the revision; its content (worker flags, env,
  CUDA-graph shapes) also decides what is compiled, so a plan changed under
  the same name gets a new fingerprint.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

# Top-level directories of a seed (the plan's kernel cache directory) and the
# packages that write them. A capture fails on a directory missing here
# (capture.sh snapshot), so a new cache is added before it is trusted.
CACHE_DIRS = {
    "triton": ["triton"],
    "inductor": ["torch"],
    "torch_extensions": ["torch"],
    "flashinfer": ["flashinfer-python", "flashinfer-cubin", "flashinfer-jit-cache"],
    "deep_gemm": ["sgl-deep-gemm"],
    "tilelang": ["tilelang", "apache-tvm-ffi"],
    "cute_dsl": ["nvidia-cutlass-dsl", "quack-kernels"],
    # SGLANG_JIT_CACHE_DIR: the in-tree C++/CUDA kernels (kernel_sources), built by nvcc.
    "jit": ["nvidia-cuda-nvcc", "cuda-python"],
}
ARCH_VARIABLES = ("TORCH_CUDA_ARCH_LIST", "FLASHINFER_CUDA_ARCH_LIST", "CUDA_ARCH_LIST")
KERNEL_SUFFIXES = {".cu", ".cuh", ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".inl"}
KERNEL_PATTERN = re.compile(
    rb"@triton\.(?:jit|autotune|heuristics)\b|@tilelang\.jit\b|@T\.(?:prim_func|macro)\b|"
    rb"@cute\.(?:jit|kernel)\b|\btorch\.compile\(|@torch\.compile\b"
)
SKIPPED_PARTS = {"__pycache__", "test", "tests", "benchmark"}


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


def collect(root: Path, environ: dict[str, str], layout: Path | None = None) -> dict:
    inputs = {
        "distributions": versions(distributions()),
        "cuda_arch_list": arch_list(environ),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "kernel_sources": kernel_sources(root),
    }
    if layout is not None:
        inputs["layout"] = hashlib.sha256(layout.read_bytes()).hexdigest()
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
