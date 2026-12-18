"""Contract tests for the Dockerfile's build stages, read as text."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = PROJECT_ROOT / "Dockerfile"

_FROM = re.compile(r"^FROM\s+(\S+)\s+AS\s+(\S+)\s*$", re.IGNORECASE)


def _logical_lines(text: str) -> list[str]:
    """Join backslash continuations and drop comments and blank lines."""
    lines: list[str] = []
    pending = ""
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.endswith("\\"):
            pending += stripped[:-1] + " "
            continue
        lines.append(pending + stripped)
        pending = ""
    return lines


def _stages() -> dict[str, tuple[str, list[str]]]:
    """Map each stage name to its base image and instructions."""
    stages: dict[str, tuple[str, list[str]]] = {}
    current: list[str] | None = None
    for line in _logical_lines(DOCKERFILE.read_text(encoding="utf-8")):
        match = _FROM.match(line)
        if match:
            current = []
            stages[match.group(2)] = (match.group(1), current)
        elif current is not None:
            current.append(line)
    return stages


def _syncs(instructions: list[str]) -> list[str]:
    """Return the `uv sync` part of every RUN that calls it."""
    return [line[line.index("uv sync") :] for line in instructions if "uv sync" in line]


@pytest.fixture(scope="module")
def stages() -> dict[str, tuple[str, list[str]]]:
    return _stages()


def test_scoring_builder_installs_no_dependency_group(
    stages: dict[str, tuple[str, list[str]]],
) -> None:
    """The scoring image gets [project] dependencies only, so never torch."""
    syncs = _syncs(stages["builder"][1])
    assert len(syncs) == 1
    assert "--no-default-groups" in syncs[0]
    assert "--group" not in syncs[0].replace("--no-default-groups", "")


def test_scoring_dependencies_are_built_without_the_project_source(
    stages: dict[str, tuple[str, list[str]]],
) -> None:
    """A code change must not invalidate the dependency stage."""
    instructions = stages["builder"][1]
    assert "--no-install-project" in _syncs(instructions)[0]
    assert not [line for line in instructions if line.startswith("COPY src")]


def test_project_is_installed_without_dependencies(
    stages: dict[str, tuple[str, list[str]]],
) -> None:
    base, instructions = stages["project"]
    assert base == "builder"
    installs = [line for line in instructions if "uv pip install" in line]
    assert len(installs) == 1
    assert "--no-deps" in installs[0]
    assert "--target /opt/project" in installs[0]


def test_serve_copies_dependencies_before_the_project(
    stages: dict[str, tuple[str, list[str]]],
) -> None:
    """The 500 MB venv layer stays cached when only the code changes."""
    instructions = stages["serve"][1]
    copies = [line for line in instructions if line.startswith("COPY --from=")]
    assert copies == [
        "COPY --from=builder /opt/venv /opt/venv",
        "COPY --from=project /opt/project /opt/project",
    ]
    env = " ".join(line for line in instructions if line.startswith("ENV"))
    assert "PYTHONPATH=/opt/project" in env


def test_nn_builder_installs_only_the_nn_group(
    stages: dict[str, tuple[str, list[str]]],
) -> None:
    syncs = _syncs(stages["nn-builder"][1])
    assert len(syncs) == 2
    for sync in syncs:
        assert "--locked" in sync
        assert "--no-default-groups" in sync
        assert re.findall(r"--group\s+(\S+)", sync) == ["nn"]
    assert "--no-install-project" in syncs[0]
    assert "--no-editable" in syncs[1]


def test_nn_builder_uses_the_ca_bundle_guard(
    stages: dict[str, tuple[str, list[str]]],
) -> None:
    for line in stages["nn-builder"][1]:
        if "uv sync" in line:
            assert "--mount=type=secret,id=ca-bundle" in line
            assert "if [ -s /run/secrets/ca-bundle.pem ]" in line


def test_nn_serve_copies_only_the_nn_venv(
    stages: dict[str, tuple[str, list[str]]],
) -> None:
    base, instructions = stages["nn-serve"]
    assert base == stages["serve"][0]
    copies = [line for line in instructions if line.startswith("COPY")]
    assert copies == ["COPY --from=nn-builder /opt/venv /opt/venv"]


def test_nn_serve_runs_as_uid_1000_with_models_outside_the_image(
    stages: dict[str, tuple[str, list[str]]],
) -> None:
    instructions = stages["nn-serve"][1]
    assert any("--uid 1000 app" in line for line in instructions)
    assert "USER app" in instructions
    env = " ".join(line for line in instructions if line.startswith("ENV"))
    assert "CS_NN_MODEL_DIR=/models/nn" in env
    assert not any(
        line.startswith("COPY") and "models" in line for line in instructions
    )


def test_nn_serve_starts_the_api_in_exec_form(
    stages: dict[str, tuple[str, list[str]]],
) -> None:
    """Exec form: the process is PID 1 and receives SIGTERM itself."""
    cmd = [line for line in stages["nn-serve"][1] if line.startswith("CMD")]
    assert len(cmd) == 1
    assert json.loads(cmd[0][len("CMD") :]) == ["cs-nn-serve"]
