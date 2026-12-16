"""Contract tests for the compose file, read as YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from test_readme import _tracked_files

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


NETWORK = "credit-net"
API_ENV = "deploy/compose/api.env"


@pytest.fixture(scope="module")
def compose() -> dict[str, Any]:
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))


def _env_keys(path: Path) -> set[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return {
        line.split("=", 1)[0].strip()
        for line in lines
        if line.strip() and not line.startswith("#")
    }


def test_every_service_joins_the_explicit_network(compose: dict[str, Any]) -> None:
    assert NETWORK in compose["networks"]
    assert [
        name
        for name, service in compose["services"].items()
        if NETWORK not in service.get("networks", [])
    ] == []


def test_api_reads_a_tracked_env_file(services: dict[str, Any]) -> None:
    """A missing env file fails `compose up`, and CI checks out only tracked files."""
    assert services["api"]["env_file"] == [API_ENV]
    assert (PROJECT_ROOT / API_ENV).is_file()
    assert API_ENV in _tracked_files()


def test_api_env_file_holds_no_credentials() -> None:
    keys = _env_keys(PROJECT_ROOT / API_ENV)
    assert keys == {"CS_MODEL_PATH", "CS_REDIS_URL", "CS_CACHE_TTL_SECONDS"}


def _env_file_paths(service: dict[str, Any]) -> list[str]:
    """`env_file` as paths, whichever of its three compose forms is used."""
    entries = service.get("env_file", [])
    if isinstance(entries, str):
        entries = [entries]
    return [
        Path(entry["path"] if isinstance(entry, dict) else entry).as_posix()
        for entry in entries
    ]


@pytest.mark.parametrize(
    "env_file", [".env", [".env"], [{"path": ".env", "required": False}]]
)
def test_env_file_paths_reads_every_compose_form(env_file: object) -> None:
    assert _env_file_paths({"env_file": env_file}) == [".env"]


def test_no_service_loads_the_project_env_file(services: dict[str, Any]) -> None:
    """The project `.env` holds the Kaggle credentials."""
    paths = [path for service in services.values() for path in _env_file_paths(service)]
    assert [path for path in paths if Path(path).name == ".env"] == []


def test_api_takes_its_settings_from_the_env_file_only(
    services: dict[str, Any],
) -> None:
    """An inline block could interpolate a credential from the project `.env`."""
    assert "environment" not in services["api"]
    assert "KAGGLE" not in COMPOSE.read_text(encoding="utf-8")
