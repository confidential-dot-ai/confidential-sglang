"""confidential/ci/image_inputs.py: the input list covers every source of both
Dockerfiles, and the input commit skips commits that change no input
(python3 -m pytest confidential/tests/ci)."""

import importlib.util
import os
import re
import shlex
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
DOCKERFILES = sorted(REPO.glob("confidential/*/Dockerfile"))

spec = importlib.util.spec_from_file_location("image_inputs", REPO / "confidential/ci/image_inputs.py")
image_inputs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(image_inputs)

INPUTS = image_inputs.read_inputs()


def _instructions(text):
    lines, current = [], ""
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.endswith("\\"):
            current += stripped[:-1] + " "
            continue
        lines.append(current + stripped)
        current = ""
    assert not current, "Dockerfile ends inside a continuation"
    return lines


def _build_context_sources(text):
    """COPY/ADD sources and RUN bind-mount sources read from the build context."""
    sources = []
    for line in _instructions(text):
        words = shlex.split(line, posix=True)
        keyword = words[0].upper()
        if keyword in ("COPY", "ADD"):
            flags = [w for w in words[1:] if w.startswith("--")]
            args = [w for w in words[1:] if not w.startswith("--")]
            if not any(f.startswith("--from=") for f in flags):
                sources += args[:-1]
        elif keyword == "RUN":
            for word in words[1:]:
                if not word.startswith("--mount="):
                    continue
                options = dict(kv.split("=", 1) for kv in word[len("--mount="):].split(",") if "=" in kv)
                if options.get("type", "bind") == "bind" and "from" not in options:
                    sources.append(options.get("source", options.get("src", ".")))
    return [s.strip("/") or "." for s in sources]


def _covered(path):
    return any(path == p or path.startswith(p + "/") for p in INPUTS)


@pytest.mark.parametrize("dockerfile", DOCKERFILES, ids=lambda p: p.parent.name)
def test_every_build_context_source_is_an_input(dockerfile):
    sources = _build_context_sources(dockerfile.read_text())
    assert sources, f"no build-context source parsed from {dockerfile}"
    missing = [s for s in sources if not _covered(s)]
    assert not missing, f"add to confidential/ci/image-inputs.txt: {missing}"


def test_the_parser_sees_copies_and_bind_mounts():
    sources = _build_context_sources((REPO / "confidential/engine/Dockerfile").read_text())
    assert "python" in sources
    assert "confidential/engine/requirements.lock" in sources
    assert "confidential/helpers/dcgm-counters.csv" in sources


@pytest.mark.parametrize("dockerfile", DOCKERFILES, ids=lambda p: p.parent.name)
def test_the_dockerfile_and_its_dockerignore_are_inputs(dockerfile):
    relative = dockerfile.relative_to(REPO).as_posix()
    assert relative in INPUTS
    assert relative + ".dockerignore" in INPUTS


def test_the_workflow_and_the_list_are_inputs():
    assert ".github/workflows/images.yml" in INPUTS
    assert "confidential/ci/image-inputs.txt" in INPUTS


def test_every_input_exists():
    missing = [p for p in INPUTS if not (REPO / p).exists()]
    assert not missing, f"stale entries in confidential/ci/image-inputs.txt: {missing}"


def _git(repo, *args):
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True, env=env).stdout.strip()


def _commit(repo, path, content, message):
    file = repo / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(content)
    _git(repo, "add", path)
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "main")
    return tmp_path


PATHS = ["python", "confidential/engine/Dockerfile"]


def test_a_commit_outside_the_inputs_keeps_the_input_commit(repo):
    built = _commit(repo, "python/sglang/x.py", "1", "input")
    _commit(repo, "confidential/ci/free-disk.sh", "1", "ci only")
    _commit(repo, "python2/y.py", "1", "a prefix of an input, not an input")
    assert image_inputs.input_commit(repo=repo, rev="HEAD", paths=PATHS) == built


def test_a_change_under_an_input_directory_moves_the_input_commit(repo):
    _commit(repo, "python/sglang/x.py", "1", "input")
    _commit(repo, "confidential/ci/free-disk.sh", "1", "ci only")
    changed = _commit(repo, "python/sglang/deep/z.py", "1", "nested input")
    assert image_inputs.input_commit(repo=repo, rev="HEAD", paths=PATHS) == changed


def test_a_merged_input_change_gives_the_merge_commit(repo):
    """A record names a main commit; never a commit of the merged branch."""
    _commit(repo, "python/sglang/x.py", "1", "input")
    _git(repo, "checkout", "-q", "-b", "feature")
    _commit(repo, "confidential/engine/Dockerfile", "FROM x", "branch input")
    _git(repo, "checkout", "-q", "main")
    _commit(repo, "README.md", "1", "main, not an input")
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge", "feature")
    merge = _git(repo, "rev-parse", "HEAD")
    _commit(repo, "docs/x.md", "1", "docs only")
    assert image_inputs.input_commit(repo=repo, rev="HEAD", paths=PATHS) == merge


def test_no_input_commit_is_an_error(repo):
    _commit(repo, "README.md", "1", "not an input")
    with pytest.raises(ValueError):
        image_inputs.input_commit(repo=repo, rev="HEAD", paths=PATHS)


def test_inputs_hash_is_graph_independent_across_a_merge(repo):
    """The wheel pin is a content hash of the inputs, not a commit SHA. A PR that
    changes a wheel input records the hash at its branch tip; after a --no-ff
    merge the input commit is the merge commit (which the PR could never record),
    but the content hash is unchanged, so the pin still validates on main."""
    paths = ["sgl-model-gateway", "confidential/base/router-wheel.Dockerfile"]
    _commit(repo, "sgl-model-gateway/src/lib.rs", "fn a() {}", "wheel source")
    _commit(repo, "confidential/base/router-wheel.Dockerfile", "FROM scratch", "wheel recipe")
    base_hash = image_inputs.inputs_hash(repo=repo, rev="HEAD", paths=paths)
    _git(repo, "checkout", "-q", "-b", "feature")
    _commit(repo, "sgl-model-gateway/src/lib.rs", "fn a() { b(); }", "change the wheel source")
    feature_hash = image_inputs.inputs_hash(repo=repo, rev="HEAD", paths=paths)
    assert feature_hash != base_hash
    _git(repo, "checkout", "-q", "main")
    _commit(repo, "README.md", "main", "not an input")
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge", "feature")
    merge = _git(repo, "rev-parse", "HEAD")
    # The input commit is the merge commit (the PR can never record its own future
    # merge SHA), but the content hash the PR recorded on its branch is unchanged.
    assert image_inputs.input_commit(repo=repo, rev=merge, paths=paths) == merge
    assert image_inputs.inputs_hash(repo=repo, rev=merge, paths=paths) == feature_hash


ROUTER_WHEEL_DOCKERFILE = REPO / "confidential/base/router-wheel.Dockerfile"
ROUTER_WHEEL_INPUTS_FILE = REPO / "confidential/base/router-wheel-inputs.txt"
ROUTER_WHEEL_INPUTS = image_inputs.read_inputs(ROUTER_WHEEL_INPUTS_FILE)


def _covered_by(path, inputs):
    return any(path == p or path.startswith(p + "/") for p in inputs)


def test_router_wheel_build_context_sources_are_wheel_inputs():
    sources = _build_context_sources(ROUTER_WHEEL_DOCKERFILE.read_text())
    assert sources
    missing = [s for s in sources if not _covered_by(s, ROUTER_WHEEL_INPUTS)]
    assert not missing, f"add to confidential/base/router-wheel-inputs.txt: {missing}"


def test_router_wheel_dockerfile_and_inputs_list_themselves():
    for path in (
        "confidential/base/router-wheel.Dockerfile",
        "confidential/base/router-wheel.Dockerfile.dockerignore",
        "confidential/base/router-wheel-inputs.txt",
    ):
        assert path in ROUTER_WHEEL_INPUTS


def test_every_router_wheel_input_exists():
    missing = [p for p in ROUTER_WHEEL_INPUTS if not (REPO / p).exists()]
    assert not missing, f"stale entries in confidential/base/router-wheel-inputs.txt: {missing}"


def test_router_wheel_inputs_are_image_inputs():
    # A change that rebuilds the wheel must also move the engine/router input
    # commit, so both images are rebuilt against the new wheel.
    missing = [p for p in ROUTER_WHEEL_INPUTS if not _covered(p)]
    assert not missing, f"not covered by confidential/ci/image-inputs.txt: {missing}"


ROUTER_WHEEL_DOCKERIGNORE = REPO / "confidential/base/router-wheel.Dockerfile.dockerignore"
ROUTER_WHEEL_DIGEST = REPO / "confidential/base/router-wheel.digest"


def _dockerignore_allowlist(text):
    """The negated (allowlisted) paths of an allowlist dockerignore (lines !path)."""
    allowed = []
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("!"):
            allowed.append(line[1:].strip().strip("/"))
    return allowed


def test_router_wheel_dockerignore_allowlist_matches_the_inputs():
    # The dockerignore allowlist (what enters the build context) and the content
    # hash inputs must cover each other: an allowed path that is not an input
    # would change the build without changing the pin, and a build-context source
    # that the allowlist drops would be silently missing from the build.
    allowed = _dockerignore_allowlist(ROUTER_WHEEL_DOCKERIGNORE.read_text())
    assert allowed, "no allowlist entries parsed from the dockerignore"
    uncovered = [p for p in allowed if not _covered_by(p, ROUTER_WHEEL_INPUTS)]
    assert not uncovered, f"allowed by the dockerignore but not a wheel input: {uncovered}"
    sources = _build_context_sources(ROUTER_WHEEL_DOCKERFILE.read_text())
    dropped = [s for s in sources if not any(s == a or s.startswith(a + "/") for a in allowed)]
    assert not dropped, f"read by the Dockerfile but dropped by the dockerignore allowlist: {dropped}"


def test_router_wheel_digest_pin_contract():
    lines = ROUTER_WHEEL_DIGEST.read_text().splitlines()
    assert len(lines) == 3, f"router-wheel.digest must be three bare lines, got {len(lines)}"
    image, content_hash, epoch = lines
    assert re.fullmatch(
        r"ghcr\.io/confidential-dot-ai/confidential-sglang/router-wheel@sha256:[0-9a-f]{64}", image
    ), f"line 1 is not the wheel image by digest: {image!r}"
    assert re.fullmatch(r"[0-9a-f]{64}", content_hash), f"line 2 is not a 64-hex content hash: {content_hash!r}"
    assert re.fullmatch(r"[0-9]+", epoch), f"line 3 is not an integer SOURCE_DATE_EPOCH: {epoch!r}"
    assert content_hash == image_inputs.inputs_hash(repo=REPO, rev="HEAD", paths=ROUTER_WHEEL_INPUTS), (
        "router-wheel.digest line 2 does not match the inputs hash at HEAD; bump the pin"
    )


def test_the_prebuilt_wheel_is_consumed_by_from_and_its_pin_is_an_input():
    # The engine and router images consume the prebuilt wheel via
    # FROM ${ROUTER_WHEEL} AS router-wheel (so _build_context_sources does not see
    # it); guard against a regression that reintroduces a locally built wheel or
    # drops coverage of the pin file.
    for name in ("engine", "router"):
        text = (REPO / f"confidential/{name}/Dockerfile").read_text()
        assert "FROM ${ROUTER_WHEEL} AS router-wheel" in text, \
            f"confidential/{name}/Dockerfile must install the prebuilt wheel via FROM ${{ROUTER_WHEEL}}"
    assert _covered("confidential/base/router-wheel.digest"), \
        "confidential/base/router-wheel.digest must be covered by confidential/ci/image-inputs.txt"
