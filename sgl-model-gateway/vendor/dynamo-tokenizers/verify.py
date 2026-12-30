#!/usr/bin/env python3
"""Check this directory against the published dynamo-tokenizers 5.0.0 crate.

Downloads the .crate from crates.io, checks its sha256 against the crates.io
index entry (the [patch] path source keeps it out of Cargo.lock), and compares
every file here with the crate's copy. Prints each file as identical, patched
(listed in PATCHED.md) or a mismatch; exits 1 on a mismatch.
    python3 sgl-model-gateway/vendor/dynamo-tokenizers/verify.py
"""

import hashlib
import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

NAME, VERSION = "dynamo-tokenizers", "5.0.0"
HERE = Path(__file__).resolve().parent
OURS = {"PATCHED.md", "verify.py"}


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def main() -> int:
    index = [json.loads(line) for line in fetch(f"https://index.crates.io/dy/na/{NAME}").decode().splitlines()]
    cksum = next(e["cksum"] for e in index if e["vers"] == VERSION)
    crate = fetch(f"https://static.crates.io/crates/{NAME}/{NAME}-{VERSION}.crate")
    if hashlib.sha256(crate).hexdigest() != cksum:
        print(f"crate sha256 does not match the index ({cksum})")
        return 1
    prefix = f"{NAME}-{VERSION}/"
    with tarfile.open(fileobj=io.BytesIO(crate), mode="r:gz") as tar:
        upstream = {m.name[len(prefix):]: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}
    notes = HERE / "PATCHED.md"
    patched = {line.split("`")[1] for line in notes.read_text().splitlines()
               if line.startswith("- `")} if notes.exists() else set()
    bad = 0
    for path in sorted(p for p in HERE.rglob("*") if p.is_file()):
        rel = path.relative_to(HERE).as_posix()
        if rel in OURS:
            continue
        if upstream.get(rel) == path.read_bytes():
            state = "identical"
        elif rel in patched and rel in upstream:
            state = "patched"
        else:
            state = "MISMATCH"
            bad += 1
        print(f"{state:9} {rel}")
    print(f"crate sha256 {cksum} (crates.io index)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
