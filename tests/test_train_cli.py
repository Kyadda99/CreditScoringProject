"""Training CLI entry point: configuration and artifact metadata."""

from __future__ import annotations

import logging

import pytest

from settings import TrainingSettings


def test_cli_defaults_come_from_training_settings() -> None:
    """CS_* variables must actually drive training, not just exist."""
    from train import build_parser

    settings = TrainingSettings(models=("xgboost",), arms=("none",))
    args = build_parser(settings).parse_args([])
    assert args.models == "xgboost"
    assert args.imbalance == "none"


def test_cli_default_models_are_the_default_grid() -> None:
    from strategies import DEFAULT_MODELS
    from train import build_parser

    args = build_parser(TrainingSettings()).parse_args([])
    assert args.models == ",".join(DEFAULT_MODELS)


def test_cli_accepts_an_opt_in_model() -> None:
    from train import build_parser

    args = build_parser(TrainingSettings()).parse_args(["--models", "knn,bagging"])
    assert args.models == "knn,bagging"


def test_champion_metadata_records_the_split_that_was_actually_used() -> None:
    """Metadata describes the run, so it must take values from the loader."""
    from data_loader import DataLoader
    from train import champion_metadata

    loader = DataLoader(test_size=0.25, random_state=7)
    metadata = champion_metadata(
        metrics={"roc_auc": 0.5},
        model_name="xgboost",
        arm="none",
        engineered=True,
        loader=loader,
        rows_train=10,
        rows_test=5,
    )
    assert metadata["test_size"] == pytest.approx(0.25)
    assert metadata["random_state"] == 7
    assert metadata["rows_train"] == 10
    assert metadata["roc_auc"] == pytest.approx(0.5)


def test_engineered_flag_defaults_to_the_setting() -> None:
    """`--no-engineered` must work, and CS_ENGINEERED must not be overwritten."""
    from train import build_parser

    off = build_parser(TrainingSettings(engineered=False))
    assert off.parse_args([]).engineered is False
    assert off.parse_args(["--engineered"]).engineered is True

    on = build_parser(TrainingSettings(engineered=True))
    assert on.parse_args([]).engineered is True
    assert on.parse_args(["--no-engineered"]).engineered is False


def test_cli_logs_info_even_after_prefect_configured_logging(
    monkeypatch: pytest.MonkeyPatch, restore_root_logging: logging.Logger
) -> None:
    """Whatever imported Prefect first, `cs-train` must show its INFO lines."""
    import flows
    import train

    root = restore_root_logging
    root.setLevel(logging.WARNING)
    calls: list[dict] = []
    monkeypatch.setattr(flows, "training_pipeline", lambda **kw: calls.append(kw))
    monkeypatch.setattr("sys.argv", ["cs-train", "--no-register"])
    train.cli()
    assert root.level == logging.INFO
    assert calls[0]["register_champion"] is False


def test_cli_rejects_an_unknown_model_before_training(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import flows
    import train

    monkeypatch.setattr(
        flows,
        "training_pipeline",
        lambda **_: pytest.fail("must refuse before training"),
    )
    monkeypatch.setattr("sys.argv", ["cs-train", "--models", "decision-tree"])
    with pytest.raises(SystemExit):
        train.cli()
