"""confidential/ci/version_release.py: the version, its changelog section and
the release notes (python3 -m pytest confidential/tests/ci)."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "confidential/ci/version_release.py"

spec = importlib.util.spec_from_file_location("version_release", SCRIPT)
version_release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(version_release)

CHANGELOG = """# Changelog

## [Unreleased]

### Added
- not yet

## [0.2.0] - 2026-12-09

### Fixed
- two

## [0.1.0] - 2026-12-02

First.
"""
D = "sha256:" + "a" * 64


def _record(commit="c" * 40):
    images = [
        {"name": name, "image": f"ghcr.io/confidential-dot-ai/confidential-sglang/{name}", "digest": D,
         "reference": f"ghcr.io/confidential-dot-ai/confidential-sglang/{name}@{D}",
         "tag": f"sha-{commit}", "builds": [D, D]}
        for name in ("engine", "router")
    ]
    return {
        "schema": "confidential.ai/confidential-sglang-images/v1",
        "repository": "https://github.com/confidential-dot-ai/confidential-sglang",
        "sourceCommit": commit, "sourceDateEpoch": 1,
        "run": {"repository": "o/r", "id": 1, "attempt": 1,
                "url": "https://github.com/o/r/actions/runs/1/attempts/1", "workflow": "w"},
        "images": images,
    }


@pytest.mark.parametrize("text", ["0.1", "v0.1.0", "0.1.0-rc1", "01.2.3", ""])
def test_version_must_be_plain_semver(text):
    with pytest.raises(version_release.VersionError):
        version_release.parse_version(text)


def test_version_reads_the_file_text():
    assert version_release.parse_version("1.20.3\n") == "1.20.3"


def test_section_is_the_body_up_to_the_next_heading():
    assert version_release.changelog_section(CHANGELOG, "0.2.0") == "### Fixed\n- two"
    assert version_release.changelog_section(CHANGELOG, "0.1.0") == "First."


@pytest.mark.parametrize(
    "text",
    [CHANGELOG.replace("## [0.2.0] - 2026-12-09", "## [0.3.0] - 2026-12-09"),
     CHANGELOG.replace("## [0.2.0] - 2026-12-09", "## [0.2.0]"),
     CHANGELOG.replace("### Fixed\n- two\n", "")],
    ids=["missing", "undated", "empty"],
)
def test_a_version_needs_a_dated_non_empty_section(text):
    with pytest.raises(version_release.VersionError):
        version_release.changelog_section(text, "0.2.0")


def test_notes_list_the_record_images():
    notes = version_release.render_notes(
        section="### Fixed\n- two", record=_record(), record_tag="images-cccccccccccc", repository="o/r")
    assert notes.startswith("### Fixed\n- two\n\n### Images\n")
    assert f"- engine: `ghcr.io/confidential-dot-ai/confidential-sglang/engine@{D}`" in notes
    assert f"- router: `ghcr.io/confidential-dot-ai/confidential-sglang/router@{D}`" in notes
    assert "[images-cccccccccccc](https://github.com/o/r/releases/tag/images-cccccccccccc)" in notes


def test_notes_command_checks_the_record(tmp_path):
    (tmp_path / "confidential").mkdir()
    (tmp_path / "confidential/VERSION").write_text("0.2.0\n")
    (tmp_path / "confidential/CHANGELOG.md").write_text(CHANGELOG)
    record = tmp_path / "r.json"
    out = tmp_path / "notes.md"

    def run():
        return subprocess.run(
            [sys.executable, "-I", str(SCRIPT), "notes", str(tmp_path), "--record", str(record),
             "--record-tag", "images-cccccccccccc", "--output", str(out)],
            capture_output=True, text=True)

    record.write_text(json.dumps(_record()))
    done = run()
    assert done.returncode == 0, done.stderr
    assert done.stdout == "0.2.0\n"
    assert "### Images" in out.read_text()
    bad = _record()
    bad["images"][0]["digest"] = "sha256:" + "b" * 64
    record.write_text(json.dumps(bad))
    assert run().returncode == 1


def test_this_repository_version_has_its_changelog_section():
    version = version_release.parse_version((REPO / version_release.VERSION_FILE).read_text())
    version_release.changelog_section((REPO / version_release.CHANGELOG_FILE).read_text(), version)
