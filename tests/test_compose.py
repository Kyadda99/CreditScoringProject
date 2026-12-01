"""Contract tests for the compose file's job-service profile, read as YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMPOSE = PROJECT_ROOT / "docker-compose.yml"
NN_SERVICES = ("nn-api", "nn-worker")


@pytest.fixture(scope="module")
def services() -> dict[str, Any]:
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]


def test_redis_serves_both_profiles(services: dict[str, Any]) -> None:
    assert {"serve", "nn"} <= set(services["redis"]["profiles"])


@pytest.mark.parametrize("name", NN_SERVICES)
def test_nn_services_run_the_nn_image_in_the_nn_profile_only(
    services: dict[str, Any], name: str
) -> None:
    service = services[name]
    assert service["profiles"] == ["nn"]
    assert service["image"] == services["nn-api"]["image"]
    assert service["build"]["target"] == "nn-serve"
    assert service["environment"]["CS_REDIS_URL"] == "redis://redis:6379/0"
    assert service["depends_on"]["redis"]["condition"] == "service_healthy"


@pytest.mark.parametrize("name", NN_SERVICES)
def test_nn_services_have_resource_limits(services: dict[str, Any], name: str) -> None:
    limits = services[name]["deploy"]["resources"]["limits"]
    assert {"cpus", "memory"} <= limits.keys()


def test_torch_threads_match_the_worker_cpu_limit(services: dict[str, Any]) -> None:
    """Without it torch starts one thread per host core under a smaller CPU quota."""
    worker = services["nn-worker"]
    cpus = float(worker["deploy"]["resources"]["limits"]["cpus"])
    assert int(worker["environment"]["OMP_NUM_THREADS"]) == max(1, int(cpus))


def test_api_is_published_on_8090_and_probed(services: dict[str, Any]) -> None:
    api = services["nn-api"]
    assert api["ports"] == ["8090:8090"]
    assert "/health" in " ".join(api["healthcheck"]["test"])


def test_worker_mounts_the_bundles_read_only(services: dict[str, Any]) -> None:
    worker = services["nn-worker"]
    assert worker["command"] == ["cs-nn-worker"]
    assert "./models/nn:/models/nn:ro" in worker["volumes"]
    assert worker["environment"]["CS_NN_MODEL_DIR"] == "/models/nn"


def test_worker_can_scale(services: dict[str, Any]) -> None:
    """A fixed name or a published port allows only one replica."""
    worker = services["nn-worker"]
    assert "container_name" not in worker
    assert "ports" not in worker


def test_worker_is_healthy_only_once_it_can_take_jobs(
    services: dict[str, Any],
) -> None:
    worker = services["nn-worker"]
    ready_file = worker["environment"]["CS_READY_FILE"]
    assert worker["healthcheck"]["test"] == ["CMD", "test", "-f", ready_file]
