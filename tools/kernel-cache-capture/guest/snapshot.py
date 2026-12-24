#!/usr/bin/env python3
"""Copy a warm kernel cache into a seed tree that fetch-model can serve.

    snapshot.py --cache /tmp/dsv41/kernel-cache --out /seed > materialized.json

Runs in the engine image (capture.sh snapshot), with the capture's /tmp mounted
read-only, so a link into the image (FlashInfer's generated sources point into
its include tree) resolves as it did for the workers. The rules:

- the top-level nv/ (CUDA_CACHE_PATH, the one cache the NVIDIA driver keys) is
  left out, so the seed depends only on the engine image and the plan;
- every symbolic link is replaced by the bytes of its target (a directory by a
  copy of its tree), because fetch-model writes only regular files;
- every regular file is copied, empty ones too (DeepGEMM's .committed markers).
  The framework's kernel-cache-manifest.py then leaves the run-time state out
  of the manifest (locks such as torch_extensions/<name>/lock, logs such as
  flashinfer_jit.log, pid files), and seed.tar holds only the files the
  manifest lists, so one rule decides what is seeded;
- anything else (a socket, a FIFO, a broken link) stops the copy.

It prints the links it replaced as JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import sys
from pathlib import Path

DRIVER_KEYED = "nv"


class SnapshotError(ValueError):
    pass


def copy_target(link: Path, dest: Path) -> dict:
    target = Path(os.path.realpath(link))
    if not target.exists():
        raise SnapshotError(f"{link} is a broken link ({os.readlink(link)})")
    if target.is_dir():
        shutil.copytree(target, dest, symlinks=False)
    else:
        shutil.copyfile(target, dest)
    return {"path": str(dest), "link": os.readlink(link), "target": str(target), "dir": target.is_dir()}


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
        if path.is_symlink():
            raise SnapshotError(f"{path} is still a link")
    return replaced


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        replaced = snapshot(args.cache, args.out)
    except (SnapshotError, OSError) as error:
        print(f"snapshot: {error}", file=sys.stderr)
        return 1
    json.dump(replaced, sys.stdout, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
