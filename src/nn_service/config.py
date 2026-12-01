"""Job service configuration, read from the environment and .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class NNServiceSettings(BaseSettings):
    """Settings shared by the job API and the worker.

    Attributes:
        redis_url: Job store. Both processes refuse to start without it.
        nn_model_dir: Directory holding both network bundles, read by the
            worker at startup.
        job_ttl_seconds: How long a job and its result stay readable.
        max_upload_bytes: Largest accepted document upload.
        ready_file: Touched by the worker once it can take jobs and removed
            when it stops; a readiness probe checks it. Unset, none is written.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="CS_",
        extra="ignore",
    )

    redis_url: str | None = None
    nn_model_dir: Path = Path("models/nn")
    job_ttl_seconds: int = Field(default=3600, gt=0)
    max_upload_bytes: int = Field(default=5_000_000, gt=0)
    ready_file: Path | None = None


@lru_cache
def get_settings() -> NNServiceSettings:
    """Return the settings, built once per process."""
    return NNServiceSettings()
