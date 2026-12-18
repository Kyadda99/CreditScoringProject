"""The runbook shows every container and cluster operation it is cited for."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

RUNBOOK = Path(__file__).resolve().parents[1] / "deploy" / "RUNBOOK.md"

OPERATIONS = (
    "docker stop",
    "docker kill",
    "docker image prune",
    "docker container prune",
    "docker exec -it",
    "docker stats",
    "docker history",
    "docker image ls",
    "docker builder prune",
    "kubectl create namespace",
    "kubectl run",
    "--rm",
    "svc.cluster.local",
    "kubectl delete -k",
    "kind delete cluster",
    "kubectl exec -it",
    "kubectl port-forward",
)


def _text() -> str:
    return RUNBOOK.read_text(encoding="utf-8")


@pytest.mark.parametrize("operation", OPERATIONS)
def test_runbook_shows_every_required_operation(operation: str) -> None:
    assert operation in _text()


@pytest.mark.parametrize("tool", ["docker cp", "kubectl cp"])
def test_runbook_copies_both_ways(tool: str) -> None:
    """One copy out of the container or pod, and one into it."""
    lines = [
        line.strip() for line in _text().splitlines() if line.strip().startswith(tool)
    ]
    source = re.compile(rf"^{tool} \S+:")
    target = re.compile(rf"^{tool} \S+ \S+:")
    assert any(source.match(line) for line in lines)
    assert any(target.match(line) for line in lines)


def test_runbook_stack_sequence_builds_what_the_ci_overlay_runs() -> None:
    """The CI overlay pins `credit-scoring/api:ci` and requires `CS_MODEL_DIR`."""
    text = _text()
    assert "-t credit-scoring/api:ci" in text
    assert "export CS_MODEL_DIR=" in text


def test_runbook_documents_manual_rollback() -> None:
    text = _text()
    assert "gcloud run services update-traffic" in text
    assert "--to-revisions" in text
    assert "gcloud run revisions list" in text


def test_runbook_reads_the_code_where_the_image_installs_it() -> None:
    """The serve image keeps the project in /opt/project, not in the venv."""
    assert "site-packages/api" not in _text()
    assert "/opt/project/api/schemas.py" in _text()
