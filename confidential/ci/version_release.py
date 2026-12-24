#!/usr/bin/env python3
"""Plan the versioned release of one main commit (release-version workflow).

``confidential/VERSION`` holds the version (X.Y.Z); ``confidential/CHANGELOG.md``
must have its ``## [X.Y.Z] - YYYY-MM-DD`` section. The release points at the
image build record of the commit's input commit, checked with
release_record.py, and its notes are that section plus the image references.

  version_release.py version ROOT
  version_release.py notes ROOT --record F --record-tag T --output F
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import release_record  # noqa: E402

VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
HEADING = re.compile(r"## \[([^]]+)\](?: - (\d{4}-\d{2}-\d{2}))?\s*")
VERSION_FILE = "confidential/VERSION"
CHANGELOG_FILE = "confidential/CHANGELOG.md"


class VersionError(ValueError):
    pass


def parse_version(text: str) -> str:
    version = text.strip()
    if not VERSION.fullmatch(version):
        raise VersionError(f"{VERSION_FILE} must hold X.Y.Z, got {version!r}")
    return version


def changelog_section(text: str, version: str) -> str:
    """Body of the version's section, without its heading."""
    body, found = [], False
    for line in text.splitlines():
        heading = HEADING.fullmatch(line)
        if heading:
            if found:
                break
            if heading.group(1) == version:
                if not heading.group(2):
                    raise VersionError(f"## [{version}] needs a date: ## [{version}] - YYYY-MM-DD")
                found = True
            continue
        if found:
            body.append(line)
    if not found:
        raise VersionError(f"{CHANGELOG_FILE} has no ## [{version}] section")
    section = "\n".join(body).strip()
    if not section:
        raise VersionError(f"the ## [{version}] section of {CHANGELOG_FILE} is empty")
    return section


def render_notes(*, section: str, record: dict, record_tag: str, repository: str) -> str:
    lines = [section, "", "### Images", ""]
    lines += [f"- {image['name']}: `{image['reference']}`" for image in record["images"]]
    lines += [
        "",
        f"Built from {repository}@{record['sourceCommit']}; build record "
        f"[{record_tag}](https://github.com/{repository}/releases/tag/{record_tag}).",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    version_cmd = sub.add_parser("version", help="print the version after checking its changelog section")
    version_cmd.add_argument("root", type=Path)
    notes_cmd = sub.add_parser("notes", help="write the release notes")
    notes_cmd.add_argument("root", type=Path)
    notes_cmd.add_argument("--record", type=Path, required=True)
    notes_cmd.add_argument("--record-tag", required=True)
    notes_cmd.add_argument("--repository", default="confidential-dot-ai/confidential-sglang")
    notes_cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        version = parse_version((args.root / VERSION_FILE).read_text())
        section = changelog_section((args.root / CHANGELOG_FILE).read_text(), version)
        if args.command == "notes":
            record = release_record.check(json.loads(args.record.read_text()))
            args.output.write_text(
                render_notes(section=section, record=record, record_tag=args.record_tag,
                             repository=args.repository)
            )
    except (VersionError, release_record.RecordError) as error:
        print(f"version_release: {error}", file=sys.stderr)
        return 1
    print(version)
    return 0


if __name__ == "__main__":
    sys.exit(main())
