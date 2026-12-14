"""Training-side configuration, read from the environment and .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from config import DATA_PATH
from strategies import DEFAULT_MODELS, ESTIMATOR_STRATEGIES, IMBALANCE_STRATEGIES


class TrainingSettings(BaseSettings):
    """Training parameters. Every field has a default.

    Attributes:
        data_path: Path to the training set.
        test_size: Test set fraction.
        cv_splits: Number of folds used to choose the threshold.
        models: Algorithms in the grid; names outside the strategy registry
            are rejected here, before any data is loaded.
        arms: Imbalance arms in the grid; validated the same way.
        engineered: Whether to compute derived features.
        track: Whether to record runs in MLflow.
    """

    model_config = SettingsConfigDict(env_file=".env", env_prefix="CS_", extra="ignore")

    data_path: Path = DATA_PATH
    test_size: float = 0.2
    cv_splits: int = 5
    models: tuple[str, ...] = DEFAULT_MODELS
    arms: tuple[str, ...] = tuple(IMBALANCE_STRATEGIES)
    engineered: bool = True
    track: bool = True

    @field_validator("models")
    @classmethod
    def _known_models(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        return _known(names, ESTIMATOR_STRATEGIES, "model")

    @field_validator("arms")
    @classmethod
    def _known_arms(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        return _known(names, IMBALANCE_STRATEGIES, "imbalance arm")


def _known(names: tuple[str, ...], registry: dict, kind: str) -> tuple[str, ...]:
    unknown = [name for name in names if name not in registry]
    if unknown:
        allowed = ", ".join(registry)
        raise ValueError(f"Unknown {kind}: {', '.join(unknown)}. Allowed: {allowed}.")
    return names


@lru_cache
def get_training_settings() -> TrainingSettings:
    """Return the training settings, built once per process."""
    return TrainingSettings()
