"""Keeps the README runnable: its example request, links and commands."""

from __future__ import annotations

import json
import re
import subprocess
import tomllib
from pathlib import Path
from typing import Any

from api.schemas import ScoreRequest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
README = PROJECT_ROOT / "README.md"
SMOKE = PROJECT_ROOT / "deploy" / "k8s" / "smoke.sh"
PYPROJECT = PROJECT_ROOT / "pyproject.toml"

PAYLOAD = re.compile(r"-d '(\{.*?\})'", re.DOTALL)
LINK = re.compile(r"\]\(([^)#\s]+)")


def _payload_after(text: str, marker: str) -> dict[str, Any]:
    """Returns the first `-d '{...}'` JSON body that follows `marker`."""
    start = text.index(marker)
    match = PAYLOAD.search(text, start)
    assert match is not None, f"no -d '{{...}}' payload after {marker!r}"
    return json.loads(match.group(1))


def _readme() -> str:
    return README.read_text(encoding="utf-8")


def _tracked_files() -> set[str]:
    result = subprocess.run(
        ["git", "ls-files"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return set(result.stdout.splitlines())


def test_readme_score_example_is_a_valid_score_request() -> None:
    ScoreRequest.model_validate(_payload_after(_readme(), "/score"))


def test_readme_score_example_matches_the_smoke_payload() -> None:
    readme = _payload_after(_readme(), "/score")
    smoke = _payload_after(SMOKE.read_text(encoding="utf-8"), "/score")
    assert readme == smoke


def test_readme_links_point_at_tracked_files() -> None:
    tracked = _tracked_files()
    targets = [t for t in LINK.findall(_readme()) if "://" not in t]
    missing = [
        t
        for t in targets
        if not any(
            path == t.rstrip("/") or path.startswith(t.rstrip("/") + "/")
            for path in tracked
        )
    ]
    assert targets, "README links to no repository files"
    assert missing == []


def _names_script(readme: str, name: str) -> bool:
    """Whether `name` appears whole; `cs-train-text` does not count as `cs-train`."""
    return re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", readme) is not None


def test_readme_names_every_project_script() -> None:
    scripts = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    readme = _readme()
    assert [
        name for name in scripts["scripts"] if not _names_script(readme, name)
    ] == []


def test_a_longer_script_name_does_not_count_for_a_shorter_one() -> None:
    assert not _names_script("uv run cs-train-text", "cs-train")
    assert _names_script("uv run cs-train  # grid", "cs-train")
    assert _names_script("`cs-train`.", "cs-train")


def _results_section() -> str:
    text = _readme()
    start = text.index("\n## Results")
    end = text.index("\n## ", start + 1)
    return text[start:end]


def test_readme_results_have_no_model_scored_at_half() -> None:
    rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in _results_section().splitlines()
        if line.startswith("|") and not line.startswith("|---")
    ]
    header, body = rows[0], rows[1:]
    column = header.index("Threshold")
    assert body, "the Results section has no table"
    assert all(row[column].strip("*") != "0.5" for row in body)


def test_readme_results_say_each_model_has_its_own_threshold() -> None:
    assert "its own out-of-fold threshold" in _results_section()


CREDENTIALS = (
    "Budowanie modeli uczenia maszynowego",
    "Budowanie modeli z wykorzystaniem sieci neuronowych",
    "Implementacja systemow AI",
    "Wdrazanie modeli AI",
)


def _section(text: str, heading: str) -> str:
    start = text.index(heading)
    end = text.find("\n## ", start + 1)
    return text[start : end if end != -1 else len(text)]


def test_readme_maps_each_credential_to_evidence() -> None:
    evidence = _section(_readme(), "\n## Evidence by credential")
    for name in CREDENTIALS:
        assert f"\n### {name}" in evidence, name
        subsection = _section(evidence, f"\n### {name}").split("\n### ")[1]
        assert LINK.search(subsection), f"{name} links to no repository file"


def test_readme_states_promotion_rules() -> None:
    rules = _section(_readme(), "\n## Environments and promotion")
    for needle in ("`dev`", "`production`", "`main`", "deploy/model-version"):
        assert needle in rules, needle
    assert "rolls traffic back" in rules


def test_no_tracked_file_uses_the_plain_http_cluster_urls() -> None:
    """The Ingress redirects plain HTTP, so these URLs only answer 308."""
    pattern = re.compile(r"http://(credit|nn)-(dev|prod)\.localtest\.me")
    suffixes = {".md", ".py", ".sh", ".yml", ".yaml"}
    offenders = []
    for name in sorted(_tracked_files()):
        path = PROJECT_ROOT / name
        if not path.is_file() or path.suffix not in suffixes:
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if "expects a redirect to https" in line:
                continue
            offenders += [f"{name}: {m.group(0)}" for m in pattern.finditer(line)]
    assert offenders == []


def test_runbook_smoke_transcript_shows_https_and_the_redirect() -> None:
    runbook = (PROJECT_ROOT / "deploy" / "RUNBOOK.md").read_text(encoding="utf-8")
    assert "smoke.sh https://credit-dev.localtest.me" in runbook
    assert "308 https://credit-dev.localtest.me/health" in runbook


def test_where_things_are_lists_the_deployment_and_timing_tools() -> None:
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    table = readme.split("## Where things are", 1)[1].split("\n## ", 1)[0]
    for path in (
        "deploy/cloudrun/traffic.sh",
        "deploy/k8s/tls.sh",
        "scripts/ci_summary.py",
        "scripts/measure_pools.py",
        "src/publish.py",
    ):
        assert f"[`{path}`]({path})" in table, path


def test_runbook_intro_says_the_cloud_run_section_is_commands_only() -> None:
    runbook = (PROJECT_ROOT / "deploy" / "RUNBOOK.md").read_text(encoding="utf-8")
    intro = runbook.split("\n## ", 1)[0]
    assert "Cloud Run" in intro


def test_where_things_are_points_to_the_manual_rollback() -> None:
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    row = next(
        line
        for line in readme.splitlines()
        if line.startswith("| [`deploy/RUNBOOK.md`]")
    )
    assert "Cloud Run" in row
