""".github/workflows/images.yml: who may publish and how the release record is
signed (python3 -m pytest confidential/tests/ci)."""

import os
import subprocess
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
WORKFLOW = yaml.safe_load((REPO / ".github/workflows/images.yml").read_text())
JOBS = WORKFLOW["jobs"]
IDENTITY = "https://github.com/confidential-dot-ai/confidential-sglang/.github/workflows/images.yml@refs/heads/main"
RECORD, BUNDLE = "dist/images-0123456789ab.json", "dist/images-0123456789ab.sigstore.json"


def _step(job, name):
    names = [step.get("name") for step in JOBS[job]["steps"]]
    return names.index(name), JOBS[job]["steps"][names.index(name)]


def _run(script, tmp_path, tools, env):
    """Run a step with stub tools; return the process and the logged calls."""
    log = tmp_path / "calls"
    log.touch()
    for tool, body in tools.items():
        path = tmp_path / "bin" / tool
        path.parent.mkdir(exist_ok=True)
        path.write_text(f'#!/bin/bash\necho "{tool} $*" >> "{log}"\n{body}\n')
        path.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}/bin:{os.environ['PATH']}", **env}
    done = subprocess.run(["bash", "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True)
    return done, log.read_text().splitlines()


def test_only_the_release_job_gets_an_id_token():
    assert "id-token" not in WORKFLOW["permissions"]
    assert [name for name, job in JOBS.items() if "id-token" in job.get("permissions", {})] == ["release"]


def test_the_record_is_signed_and_verified(tmp_path):
    env = {"SHORT": "0123456789ab", "SOURCE_REPOSITORY": WORKFLOW["env"]["SOURCE_REPOSITORY"]}
    done, calls = _run(_step("release", "sign the record")[1]["run"], tmp_path, {"cosign": ""}, env)
    assert done.returncode == 0, done.stderr
    assert calls == [
        f"cosign sign-blob --yes --bundle {BUNDLE} {RECORD}",
        f"cosign verify-blob --bundle {BUNDLE} --certificate-identity {IDENTITY}"
        f" --certificate-oidc-issuer https://token.actions.githubusercontent.com {RECORD}",
    ]


def test_a_failed_verification_stops_the_job_before_the_release(tmp_path):
    index, step = _step("release", "sign the record")
    env = {"SHORT": "0123456789ab", "SOURCE_REPOSITORY": WORKFLOW["env"]["SOURCE_REPOSITORY"]}
    done, _ = _run(step["run"], tmp_path, {"cosign": '[[ "$1" != verify-blob ]]'}, env)
    assert done.returncode != 0
    assert "continue-on-error" not in step
    assert index < _step("release", "upload the record")[0] < _step("release", "create the release")[0]


def test_the_bundle_is_published_beside_the_record():
    short = "${{ needs.source.outputs.short }}"
    upload = _step("release", "upload the record")[1]["with"]["path"].split("\n")
    assert [line for line in upload if line] == [f"dist/images-{short}.json", f"dist/images-{short}.sigstore.json"]
    create = _step("release", "create the release")[1]["run"]
    assert '"dist/images-$SHORT.json" "dist/images-$SHORT.sigstore.json"' in create


@pytest.mark.parametrize(
    "ref, publish, refused",
    [
        ("refs/heads/main", "true", False),
        ("refs/heads/topic", "true", True),
        ("refs/tags/v1", "true", True),
        ("refs/heads/topic", "false", False),
    ],
)
def test_only_a_run_on_main_publishes(tmp_path, ref, publish, refused):
    head = "a" * 40
    tools = {
        "git": f'case "$1" in rev-parse) echo {head} ;; show) echo 1 ;; esac',
        "python3": f"echo {head}",
        "curl": "printf 404",
    }
    env = {"WANT": head, "PUBLISH": publish, "GITHUB_REF": ref, "GH_TOKEN": "", "RELEASE_REPOSITORY": "o/r",
           "GITHUB_OUTPUT": str(tmp_path / "output"), "GITHUB_STEP_SUMMARY": str(tmp_path / "summary")}
    done, _ = _run(_step("source", "resolve the input commit")[1]["run"], tmp_path, tools, env)
    assert (done.returncode != 0) == refused, done.stdout + done.stderr
    assert ("refusing to publish" in done.stdout) == refused
