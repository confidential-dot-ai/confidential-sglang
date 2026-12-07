#!/usr/bin/env python3
"""The input commit of the engine and router images.

The input commit of a revision is the newest commit on its first-parent line
that changed an image input (image-inputs.txt). Every input is byte-identical
at the revision and at its input commit, so the images built from both are
identical; the images workflow builds, tags and records the input commit.

  image_inputs.py commit [--repo DIR] [--inputs FILE] [REV]   input commit of REV
  image_inputs.py inputs-hash [--repo DIR] [--inputs FILE] [REV]  content hash of the inputs
  image_inputs.py paths [--inputs FILE]                      print the input paths
"""
from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

INPUTS_FILE = Path(__file__).resolve().with_name("image-inputs.txt")
COMMIT = re.compile(r"[0-9a-f]{40}")


def read_inputs(path: Path = INPUTS_FILE) -> list[str]:
    paths = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            if line.startswith("/") or line.endswith("/") or ".." in line.split("/"):
                raise ValueError(f"{path}: not a plain repository path: {line!r}")
            paths.append(line)
    if not paths:
        raise ValueError(f"{path}: no input paths")
    return paths


def input_commit(*, repo: Path, rev: str, paths: list[str]) -> str:
    # --first-parent: on main, the merge commit, never a commit of the merged branch.
    # ":(literal)": a path is never read as a glob.
    out = subprocess.run(
        ["git", "-C", str(repo), "log", "-1", "--first-parent", "--format=%H", "--end-of-options", rev, "--",
         *(f":(literal){p}" for p in paths)],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if not COMMIT.fullmatch(out):
        raise ValueError(f"no commit reachable from {rev} changes an image input")
    return out


def inputs_hash(*, repo: Path, rev: str, paths: list[str]) -> str:
    # A commit-graph-independent digest of the input content: the git object ids
    # of every input blob at REV (git ls-tree -r). Identical bytes give identical
    # object ids, so the hash is the same at a branch tip and at its --no-ff merge
    # commit, and it changes iff an input's content changes. This is what the
    # images workflow pins the wheel against (SOURCE_DATE_EPOCH is pinned
    # separately, not derived from the commit), so the pin validates identically
    # on the PR branch and after the PR merges to main.
    # ":(literal)": a path is never read as a glob.
    out = subprocess.run(
        ["git", "-C", str(repo), "ls-tree", "-r", "--end-of-options", rev, "--",
         *(f":(literal){p}" for p in paths)],
        check=True, capture_output=True,
    ).stdout
    if not out.strip():
        raise ValueError(f"no input blobs reachable from {rev}")
    return hashlib.sha256(out).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    commit = sub.add_parser("commit")
    commit.add_argument("--repo", type=Path, default=Path("."))
    commit.add_argument("--inputs", type=Path, default=INPUTS_FILE)
    commit.add_argument("rev", nargs="?", default="HEAD")
    inputs_hash_parser = sub.add_parser("inputs-hash")
    inputs_hash_parser.add_argument("--repo", type=Path, default=Path("."))
    inputs_hash_parser.add_argument("--inputs", type=Path, default=INPUTS_FILE)
    inputs_hash_parser.add_argument("rev", nargs="?", default="HEAD")
    paths_parser = sub.add_parser("paths")
    paths_parser.add_argument("--inputs", type=Path, default=INPUTS_FILE)
    args = parser.parse_args(argv)
    paths = read_inputs(args.inputs)
    if args.command == "paths":
        print("\n".join(paths))
    elif args.command == "inputs-hash":
        print(inputs_hash(repo=args.repo, rev=args.rev, paths=paths))
    else:
        print(input_commit(repo=args.repo, rev=args.rev, paths=paths))
    return 0


if __name__ == "__main__":
    sys.exit(main())
