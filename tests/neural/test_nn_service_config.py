from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from nn_service.config import NNServiceSettings

_VARS = (
    "CS_REDIS_URL",
    "CS_NN_MODEL_DIR",
    "CS_JOB_TTL_SECONDS",
    "CS_MAX_UPLOAD_BYTES",
    "CS_READY_FILE",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (*_VARS, "REDIS_URL"):
        monkeypatch.delenv(name, raising=False)


def test_defaults() -> None:
    settings = NNServiceSettings(_env_file=None)
    assert settings.redis_url is None
    assert settings.nn_model_dir == Path("models/nn")
    assert settings.job_ttl_seconds == 3600
    assert settings.max_upload_bytes == 5_000_000
    assert settings.ready_file is None


def test_reads_prefixed_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CS_REDIS_URL", "redis://localhost:6379/0")
    monkeypatch.setenv("CS_NN_MODEL_DIR", "/models/nn")
    monkeypatch.setenv("CS_JOB_TTL_SECONDS", "60")
    monkeypatch.setenv("CS_MAX_UPLOAD_BYTES", "1000")
    monkeypatch.setenv("CS_READY_FILE", "/tmp/ready")
    settings = NNServiceSettings(_env_file=None)
    assert settings.ready_file == Path("/tmp/ready")
    assert settings.redis_url == "redis://localhost:6379/0"
    assert settings.nn_model_dir == Path("/models/nn")
    assert settings.job_ttl_seconds == 60
    assert settings.max_upload_bytes == 1000


def test_unprefixed_redis_url_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REDIS_URL", "redis://elsewhere:6379/0")
    assert NNServiceSettings(_env_file=None).redis_url is None


@pytest.mark.parametrize("field", ["job_ttl_seconds", "max_upload_bytes"])
def test_non_positive_limits_rejected(field: str) -> None:
    with pytest.raises(ValidationError):
        NNServiceSettings(_env_file=None, **{field: 0})
