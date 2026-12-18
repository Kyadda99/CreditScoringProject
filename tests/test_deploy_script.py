"""deploy/k8s/deploy.sh run end to end against stub docker and kubectl.

The script runs from a copy of deploy/ inside a temporary repository, so the
model files it finds are the ones each test writes.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from config import DOCUMENT_MODEL_FILENAME, TEXT_MODEL_FILENAME

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")

pytestmark = pytest.mark.skipif(
    BASH is None or "system32" in BASH.lower(),
    reason="needs a POSIX bash (Git Bash on Windows), not the WSL launcher",
)

STUB = """#!/usr/bin/env bash
echo "$(basename "$0") $*" >> "$CALLS"
cat >/dev/null 2>&1 <&0 || true
"""


def _deploy(tmp_path: Path, bundles: tuple[str, ...]) -> tuple[int, str, list[str]]:
    repo = tmp_path / "repo"
    shutil.copytree(
        PROJECT_ROOT / "deploy",
        repo / "deploy",
        ignore=shutil.ignore_patterns("secret.env", "tls.crt", "tls.key", "tls"),
    )
    (repo / "models" / "nn").mkdir(parents=True)
    (repo / "models" / "pipeline.joblib").write_bytes(b"model")
    for name in bundles:
        (repo / "models" / "nn" / name).write_bytes(b"bundle")

    stubs = tmp_path / "bin"
    stubs.mkdir()
    for tool in ("docker", "kubectl"):
        path = stubs / tool
        path.write_text(STUB, encoding="utf-8", newline="\n")
        path.chmod(0o755)

    calls = tmp_path / "calls.txt"
    calls.touch()
    env = dict(os.environ)
    env["PATH"] = f"{stubs}{os.pathsep}{env['PATH']}"
    env["CALLS"] = calls.as_posix()
    env["CS_CA_BUNDLE"] = ""
    env["SSL_CERT_FILE"] = ""
    env["HOME"] = tmp_path.as_posix()
    result = subprocess.run(
        [str(BASH), (repo / "deploy" / "k8s" / "deploy.sh").as_posix(), "dev"],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    lines = calls.read_text(encoding="utf-8").splitlines()
    return result.returncode, result.stdout + result.stderr, lines


def _kubectl(calls: list[str]) -> list[str]:
    return [line for line in calls if line.startswith("kubectl ")]


def test_without_bundles_the_worker_is_parked_and_the_deploy_succeeds(
    tmp_path: Path,
) -> None:
    rc, output, calls = _deploy(tmp_path, bundles=(TEXT_MODEL_FILENAME,))
    assert rc == 0, output
    kubectl = _kubectl(calls)
    assert "kubectl -n credit-dev scale deployment/nn-worker --replicas=0" in kubectl
    assert not any("rollout status deployment/nn-worker" in c for c in kubectl)
    restart = [c for c in kubectl if "rollout restart" in c]
    assert restart and all("nn-worker" not in c for c in restart)
    assert any("rollout status deployment/nn-api" in c for c in kubectl)
    assert DOCUMENT_MODEL_FILENAME in output


def test_with_both_bundles_the_deploy_waits_for_the_workers(tmp_path: Path) -> None:
    rc, output, calls = _deploy(
        tmp_path, bundles=(DOCUMENT_MODEL_FILENAME, TEXT_MODEL_FILENAME)
    )
    assert rc == 0, output
    kubectl = _kubectl(calls)
    assert not any(" scale " in c for c in kubectl)
    assert any("rollout restart" in c and "deployment/nn-worker" in c for c in kubectl)
    assert any("rollout status deployment/nn-worker" in c for c in kubectl)


def test_both_images_are_built_and_side_loaded(tmp_path: Path) -> None:
    rc, output, calls = _deploy(tmp_path, bundles=())
    assert rc == 0, output
    builds = [c for c in calls if c.startswith("docker build")]
    assert any("--target serve" in c and "credit-scoring/api:dev" in c for c in builds)
    assert any(
        "--target nn-serve" in c and "credit-scoring/nn:dev" in c for c in builds
    )
    saved = [c for c in calls if c.startswith("docker save")]
    assert {
        "docker save credit-scoring/api:dev",
        "docker save credit-scoring/nn:dev",
    } <= set(saved)
