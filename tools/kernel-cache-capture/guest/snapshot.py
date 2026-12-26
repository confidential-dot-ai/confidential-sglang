#!/usr/bin/env python3
"""Copy a warm kernel cache into a seed tree that fetch-model can serve.

    snapshot.py --cache /tmp/dsv41/kernel-cache --out /seed > materialized.json
    snapshot.py --cache /tmp/dsv41/kernel-cache --fill seed.tar > seeded.json

Runs in the engine image (capture.sh snapshot), with the capture's /tmp mounted
read-only, so a link into the image (FlashInfer's generated sources point into
its include tree) resolves as it did for the workers. The rules:

- the top-level nv/ (CUDA_CACHE_PATH, the one cache the NVIDIA driver keys) is
  left out, so the seed depends only on the engine image and the plan;
- every symbolic link is replaced by the bytes of its target (a directory by a
  copy of its tree), because fetch-model writes only regular files;
- every regular file is copied, empty ones too (DeepGEMM's .committed markers).
  The framework's kernel-cache-manifest.py (with confidential-inference#532;
  an older one keeps it) then leaves the run-time state out
  of the manifest (locks such as torch_extensions/<name>/lock, logs such as
  flashinfer_jit.log, pid files), and seed.tar holds only the files the
  manifest lists, so one rule decides what is seeded;
- anything else (a socket, a FIFO, a broken link) stops the copy.

It prints the links it replaced as JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import sys
import tarfile
from collections.abc import Iterable
from pathlib import Path

DRIVER_KEYED = "nv"


class SnapshotError(ValueError):
    pass


def copy_file(source: str | Path, dest: str | Path) -> None:
    """Copy a regular file; refuse a device, socket or FIFO (also inside a linked directory)."""
    if not stat.S_ISREG(os.stat(source).st_mode):
        raise SnapshotError(f"{source} is not a regular file")
    shutil.copyfile(source, dest)


def copy_target(link: Path, dest: Path) -> dict:
    target = Path(os.path.realpath(link))
    if not target.exists():
        raise SnapshotError(f"{link} is a broken link ({os.readlink(link)})")
    if target.is_dir():
        shutil.copytree(target, dest, symlinks=False, copy_function=copy_file)
    else:
        copy_file(target, dest)
    return {"path": str(dest), "link": os.readlink(link), "target": str(target), "dir": target.is_dir()}


def seed_files(seed: Path, paths: list[str]) -> bytes:
    """`paths` as a NUL-separated tar file list, if each is a regular file inside `seed` reached
    through directories only: no absolute path, no `.` or `..` part, no leading `-`, no link."""
    for path in paths:
        parts = path.split("/")
        if not path or "\0" in path or path.startswith(("/", "-")) or any(part in ("", ".", "..") for part in parts):
            raise SnapshotError(f"{path!r} is not a relative path inside the seed")
        for depth in range(1, len(parts)):
            if not stat.S_ISDIR(os.lstat(seed.joinpath(*parts[:depth])).st_mode):
                raise SnapshotError(f"{path!r} goes through a link or a file")
        if not stat.S_ISREG(os.lstat(seed.joinpath(*parts)).st_mode):
            raise SnapshotError(f"{path!r} is not a regular file")
    return b"".join(path.encode() + b"\0" for path in paths)


def unnamed(seed: Path, names: Iterable[str]) -> list[str]:
    """The top-level entries of `seed` that are not a directory in `names` (an empty one too)."""
    return sorted(path.name for path in seed.iterdir() if path.name not in names or path.is_symlink() or not path.is_dir())


def fill(seed_tar: Path, cache: Path) -> dict[str, str]:
    """Unpack a seed.tar of an earlier capture into `cache` (regular files and directories only)
    and return the SHA-256 of each file by path: the seed a --verify-seed capture starts from."""
    cache.mkdir(parents=True, exist_ok=True)
    with tarfile.open(seed_tar) as tar:
        tar.extractall(cache, filter="data")
    return {path.relative_to(cache).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(cache.rglob("*")) if path.is_file()}


def new_files(seeded: dict[str, str], files: list[dict]) -> list[str]:
    """The manifest files that the seed did not hold with the same content: what the start and
    the smoke chat compiled although the seed was in place."""
    return sorted(f["path"] for f in files if seeded.get(f["path"]) != f["content_sha256"])


def snapshot(cache: Path, out: Path) -> list[dict]:
    if not cache.is_dir():
        raise SnapshotError(f"{cache} is not a directory")
    replaced = []
    for directory, dirs, files in os.walk(cache):
        here = Path(directory)
        relative = here.relative_to(cache)
        if relative == Path("."):
            dirs[:] = [name for name in dirs if name != DRIVER_KEYED]
            files = [name for name in files if name != DRIVER_KEYED]
        (out / relative).mkdir(parents=True, exist_ok=True)
        for name in list(dirs):
            if (here / name).is_symlink():
                dirs.remove(name)
                files.append(name)
        for name in sorted(files):
            source, dest = here / name, out / relative / name
            mode = source.lstat().st_mode
            if stat.S_ISLNK(mode):
                entry = copy_target(source, dest)
                entry["path"] = str((relative / name).as_posix())
                replaced.append(entry)
            elif stat.S_ISREG(mode):
                shutil.copyfile(source, dest)
            else:
                raise SnapshotError(f"{source} is not a regular file")
    for path in out.rglob("*"):
        mode = path.lstat().st_mode
        if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            raise SnapshotError(f"{path} is not a regular file or a directory")
    return replaced


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fill", type=Path, help="unpack this seed.tar into --cache and print its files' SHA-256")
    args = parser.parse_args()
    if args.fill:
        json.dump(fill(args.fill, args.cache), sys.stdout, indent=1)
        return 0
    try:
        replaced = snapshot(args.cache, args.out)
    except (SnapshotError, OSError) as error:
        print(f"snapshot: {error}", file=sys.stderr)
        return 1
    json.dump(replaced, sys.stdout, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
