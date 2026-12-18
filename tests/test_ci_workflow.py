"""Contract tests for the CI job that deploys onto a kind cluster."""

from __future__ import annotations

import re
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

from load.thresholds import Thresholds

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = PROJECT_ROOT / ".github" / "workflows" / "ci.yml"
LOAD_ENV = ("CS_LOAD_MAX_FAIL_RATIO", "CS_LOAD_MAX_P95_MS", "CS_LOAD_MIN_REQUESTS")


def _load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def kind_job() -> dict[str, Any]:
    return _load(WORKFLOW)["jobs"]["kind"]


def _step(job: dict[str, Any], name: str) -> dict[str, Any]:
    matches = [s for s in job["steps"] if s.get("name") == name]
    assert matches, f"no step named {name!r}"
    return matches[0]


def _minor(version: str) -> int:
    match = re.search(r"v1\.(\d+)", version)
    assert match, f"no v1.N version in {version!r}"
    return int(match.group(1))


def test_kind_job_waits_for_build_and_unit_tests(kind_job: dict[str, Any]) -> None:
    assert set(kind_job["needs"]) == {"lint-and-test", "build"}


def test_ci_kubectl_is_within_skew_of_the_node_image(
    kind_job: dict[str, Any],
) -> None:
    cluster = _load(PROJECT_ROOT / "deploy" / "kind" / "cluster.yaml")
    node_image = cluster["nodes"][0]["image"]
    kubectl = kind_job["env"]["KUBECTL_VERSION"]
    assert abs(_minor(kubectl) - _minor(node_image)) <= 1


def test_kind_job_gates_load_with_explicit_thresholds(
    kind_job: dict[str, Any],
) -> None:
    env = kind_job["env"]
    assert set(LOAD_ENV) <= env.keys()
    Thresholds.from_env({name: str(env[name]) for name in LOAD_ENV})


def test_kind_job_keeps_evidence_of_a_red_run(kind_job: dict[str, Any]) -> None:
    assert _step(kind_job, "Cluster diagnostics")["if"] == "failure()"
    assert _step(kind_job, "Upload Locust results")["if"] == "always()"


def test_kind_job_loads_the_tag_the_dev_overlay_deploys(
    kind_job: dict[str, Any],
) -> None:
    overlay = _load(
        PROJECT_ROOT / "deploy" / "k8s" / "overlays" / "dev" / "kustomization.yaml"
    )
    tag = overlay["images"][0]["newTag"]
    tags = _step(kind_job, "Load the serving image")["with"]["tags"]
    assert tags == f"credit-scoring/api:{tag}"


def test_executed_deploy_scripts_are_executable_in_git() -> None:
    """A checkout on Linux takes the mode from the index, not the working tree."""
    listing = subprocess.run(
        ["git", "ls-files", "-s", "--", "deploy/*.sh"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    modes = {line.split("\t")[1]: line.split()[0] for line in listing}
    sourced = {"deploy/kubectl.sh"}
    for path, mode in modes.items():
        if path not in sourced:
            assert mode == "100755", f"{path} is {mode}, not executable"
    assert "deploy/k8s/smoke.sh" in modes, "smoke.sh is not tracked"


@pytest.mark.parametrize("job", ["integration", "kind"])
def test_stack_jobs_do_not_install_torch_onnx_or_transformers(job: str) -> None:
    env = _load(WORKFLOW)["jobs"][job]["env"]
    assert set(str(env.get("UV_NO_GROUP", "")).split()) == {"nn", "export", "hf"}


def test_unit_test_job_installs_torch() -> None:
    env = _load(WORKFLOW)["jobs"]["lint-and-test"]["env"]
    assert "UV_NO_GROUP" not in env


def _build_steps(job: dict[str, Any], target: str) -> list[dict[str, Any]]:
    return [
        s
        for s in job["steps"]
        if "docker/build-push-action" in s.get("uses", "")
        and s["with"].get("target") == target
    ]


def test_build_job_builds_the_nn_image_into_its_own_cache() -> None:
    """Its own scope, so the torch layers never overwrite the scoring image's."""
    build = _load(WORKFLOW)["jobs"]["build"]
    (step,) = _build_steps(build, "nn-serve")
    options = step["with"]
    assert options["cache-from"] == "type=gha,scope=nn-serve"
    assert options["cache-to"] == "type=gha,scope=nn-serve,mode=max"
    assert not options.get("push", False)
    assert not options.get("load", False)


def test_build_job_still_builds_the_scoring_image_first() -> None:
    build = _load(WORKFLOW)["jobs"]["build"]
    targets = [
        s["with"]["target"]
        for s in build["steps"]
        if "docker/build-push-action" in s.get("uses", "")
    ]
    assert targets == ["serve", "nn-serve"]


def test_kind_job_parks_the_nn_workloads_it_has_no_bundles_for(
    kind_job: dict[str, Any],
) -> None:
    names = [s.get("name") for s in kind_job["steps"]]
    park = _step(kind_job, "Park the job service")
    assert names.index("Apply the dev overlay") < names.index("Park the job service")
    assert names.index("Park the job service") < names.index("Wait for the rollout")
    assert "--replicas=0" in park["run"]
    assert "deployment/nn-api" in park["run"]
    assert "deployment/nn-worker" in park["run"]


def _audit_job() -> dict[str, Any]:
    return _load(WORKFLOW)["jobs"]["audit"]


def _step_by_id(job: dict[str, Any], step_id: str) -> dict[str, Any]:
    matches = [s for s in job["steps"] if s.get("id") == step_id]
    assert matches, f"no step with id {step_id!r}"
    return matches[0]


def test_image_audit_excludes_every_dependency_group() -> None:
    """The image installs no group, so every group must be excluded by name."""
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text("utf-8"))
    groups = set(pyproject["dependency-groups"])
    command = _step_by_id(_audit_job(), "image")["run"]
    assert set(re.findall(r"--no-group (\S+)", command)) == groups
    assert "uv audit" in command
    assert "--locked" in command
    assert "--python-platform x86_64-unknown-linux-gnu" in command


def test_image_audit_fails_the_job() -> None:
    step = _step_by_id(_audit_job(), "image")
    assert not step.get("continue-on-error", False)
    assert step.get("shell") == "bash"


def test_all_groups_audit_only_reports() -> None:
    step = _step_by_id(_audit_job(), "all")
    assert step.get("continue-on-error") is True
    assert "uv audit" in step["run"]
    assert "--no-group" not in step["run"]


def test_all_groups_audit_still_reports_when_the_blocking_one_fails() -> None:
    assert _step_by_id(_audit_job(), "all")["if"] == "${{ !cancelled() }}"


def test_audit_pins_a_uv_that_has_audit() -> None:
    (setup,) = [
        s for s in _audit_job()["steps"] if "astral-sh/setup-uv" in s.get("uses", "")
    ]
    assert setup["with"]["version"] == "0.11.14"


def test_audit_job_writes_a_summary() -> None:
    last = _audit_job()["steps"][-1]
    assert last.get("if") == "always()"
    assert "GITHUB_STEP_SUMMARY" in last["run"]
    assert "ci_summary.py audit" in last["run"]


def _pyproject() -> dict[str, Any]:
    return tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text("utf-8"))


def _unit_job() -> dict[str, Any]:
    return _load(WORKFLOW)["jobs"]["lint-and-test"]


def test_unit_tests_measure_coverage_of_src() -> None:
    command = _step_by_id(_unit_job(), "pytest")["run"]
    assert "--cov" in command
    assert "--cov-report=xml:coverage.xml" in command
    assert "--junitxml=junit-unit.xml" in command
    assert _pyproject()["tool"]["coverage"]["run"]["source"] == ["src"]


def test_coverage_stays_out_of_local_addopts() -> None:
    addopts = _pyproject()["tool"]["pytest"]["ini_options"]["addopts"]
    assert "--cov" not in addopts


def test_lint_and_test_writes_a_summary_after_failure() -> None:
    summaries = [
        s
        for s in _unit_job()["steps"]
        if s.get("if") == "always()" and "GITHUB_STEP_SUMMARY" in s.get("run", "")
    ]
    assert len(summaries) == 1
    step = str(summaries[0])
    for needle in (
        "steps.ruff.outcome",
        "steps.black.outcome",
        "junit-unit.xml",
        "coverage.xml",
    ):
        assert needle in step


def test_lint_and_test_keeps_its_reports() -> None:
    (upload,) = [
        s
        for s in _unit_job()["steps"]
        if "actions/upload-artifact" in s.get("uses", "")
    ]
    assert upload.get("if") == "always()"
    assert "junit-unit.xml" in upload["with"]["path"]
    assert "coverage.xml" in upload["with"]["path"]


@pytest.mark.parametrize(
    "job", ["lint-and-test", "audit", "build", "integration", "kind"]
)
def test_every_ci_job_writes_a_summary_even_after_failure(job: str) -> None:
    steps = _load(WORKFLOW)["jobs"][job]["steps"]
    assert any(
        s.get("if") == "always()" and "GITHUB_STEP_SUMMARY" in s.get("run", "")
        for s in steps
    )


def test_ci_has_exactly_the_summarised_jobs() -> None:
    assert set(_load(WORKFLOW)["jobs"]) == {
        "lint-and-test",
        "audit",
        "build",
        "integration",
        "kind",
    }


def test_kind_job_deploys_to_the_dev_environment(kind_job: dict[str, Any]) -> None:
    environment = kind_job["environment"]
    name = environment["name"] if isinstance(environment, dict) else environment
    assert name == "dev"


def _summary(job: dict[str, Any]) -> str:
    (step,) = [
        s
        for s in job["steps"]
        if s.get("if") == "always()" and "GITHUB_STEP_SUMMARY" in s.get("run", "")
    ]
    return str(step)


def test_kind_summary_reports_smoke_and_load(kind_job: dict[str, Any]) -> None:
    summary = _summary(kind_job)
    assert "steps.smoke.outcome" in summary
    assert "locust-ci_stats.csv" in summary
    assert _step(kind_job, "Smoke test").get("id") == "smoke"


def test_integration_tests_write_junit() -> None:
    job = _load(WORKFLOW)["jobs"]["integration"]
    assert "--junitxml=junit-integration.xml" in _step(job, "Integration tests")["run"]
    assert "junit-integration.xml" in _summary(job)


def test_build_summary_reports_both_images() -> None:
    build = _load(WORKFLOW)["jobs"]["build"]
    summary = _summary(build)
    for step_id in ("serve", "nn"):
        assert f"steps.{step_id}.outputs.imageid" in summary
        assert f"steps.{step_id}.outcome" in summary


@pytest.mark.parametrize("step_id", ["image", "all"])
def test_audit_report_keeps_the_result_line(step_id: str) -> None:
    """`uv audit` prints its `Found ...` line on stderr."""
    assert "2>&1 | tee" in _step_by_id(_audit_job(), step_id)["run"]


def _step_index(job: dict[str, Any], fragment: str) -> int:
    for index, step in enumerate(job["steps"]):
        if fragment in str(step.get("run", "")) or fragment == step.get("name"):
            return index
    raise AssertionError(f"no step matches {fragment!r}")


def test_kind_job_issues_tls_before_apply(kind_job: dict[str, Any]) -> None:
    assert _step_index(kind_job, "deploy/k8s/tls.sh dev") < _step_index(
        kind_job, "Apply the dev overlay"
    )


def test_kind_job_smoke_and_load_use_https(kind_job: dict[str, Any]) -> None:
    smoke = _step(kind_job, "Smoke test")
    assert "https://credit-dev.localtest.me credit-dev.localtest.me" in smoke["run"]
    assert smoke["env"]["SMOKE_CACERT"] == "deploy/k8s/tls/ca.crt"

    load = _step(kind_job, "Load test")
    assert "--host https://credit-dev.localtest.me" in load["run"]
    assert load["env"]["REQUESTS_CA_BUNDLE"] == "deploy/k8s/tls/ca.crt"
