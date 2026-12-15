"""LSTM depth comparison and search on a tiny synthetic corpus."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mlflow
import optuna
import pandas as pd
import pytest
import torch

import nn.text_search as text_search
from neural.test_text_training import _splits, synthetic_descriptions
from nn.text_search import (
    DROPOUT_RANGE,
    HIDDEN_CHOICES,
    LR_RANGE,
    make_objective,
    run_depth,
    run_search,
    search_splits,
    suggest_config,
)
from nn.text_training import label_classes
from nn.training import EpochRecord

CPU = torch.device("cpu")


def _full_splits() -> dict[str, pd.DataFrame]:
    frame = synthetic_descriptions(per_class=100)
    shuffled = frame.sample(frac=1.0, random_state=0).reset_index(drop=True)
    return {
        "train": shuffled.iloc[:200].reset_index(drop=True),
        "val": shuffled.iloc[200:250].reset_index(drop=True),
        "test": shuffled.iloc[250:].reset_index(drop=True),
    }


def test_search_splits_keep_every_class_and_drop_test() -> None:
    full = _full_splits()
    search = search_splits(full, fraction=0.3)
    assert set(search) == {"train", "val"}
    for name in ("train", "val"):
        full_counts = full[name]["label"].value_counts()
        counts = search[name]["label"].value_counts()
        assert set(counts.index) == set(full_counts.index)
        for label, count in full_counts.items():
            assert abs(counts[label] - 0.3 * count) <= 1
        assert set(search[name]["text"]) <= set(full[name]["text"])


def test_search_splits_keep_a_row_of_a_tiny_class() -> None:
    full = _full_splits()
    full["val"].loc[0, "label"] = "rare"
    search = search_splits(full, fraction=0.3)
    assert (search["val"]["label"] == "rare").sum() == 1


def test_search_splits_are_seeded() -> None:
    full = _full_splits()
    first, second = search_splits(full), search_splits(full)
    for name in ("train", "val"):
        pd.testing.assert_frame_equal(first[name], second[name])


def test_depth_stage_writes_table_and_overlay_without_a_bundle(
    tmp_path: Path,
) -> None:
    splits = _splits()
    results = run_depth(
        splits,
        label_classes(splits["train"]),
        report_dir=tmp_path,
        track=False,
        epochs=1,
        device=CPU,
    )
    assert set(results) == {1, 2}
    table = pd.read_csv(tmp_path / "lstm_depth.csv")
    assert list(table["depth"]) == [1, 2]
    assert table.loc[1, "parameters"] > table.loc[0, "parameters"]
    assert {"best_val_macro_f1", "test_macro_f1", "test_accuracy", "seconds"} <= set(
        table.columns
    )
    assert (tmp_path / "lstm_depth_curves.png").is_file()
    assert not list(tmp_path.rglob("*.pt"))


def _fake_result() -> dict[str, Any]:
    history = [
        EpochRecord(epoch=1, train_loss=1.0, val_loss=0.9, val_metric=0.4, lr=1e-3)
    ]
    return {
        "run_id": None,
        "metrics": {"test_macro_f1": 0.5, "test_accuracy": 0.6},
        "best_epoch": 1,
        "epochs_run": 1,
        "history": history,
        "best_val_macro_f1": 0.4,
        "n_parameters": 10,
    }


def test_cli_never_targets_the_served_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outputs: list[object] = []

    def fake(*args: object, **kwargs: object) -> dict[str, Any]:
        outputs.append(kwargs["output"])
        result = _fake_result()
        on_epoch = kwargs.get("on_epoch")
        if callable(on_epoch):
            on_epoch(result["history"][0])
        return result

    csv = tmp_path / "descriptions.csv"
    synthetic_descriptions().rename(
        columns={"text": "desc", "label": "purpose"}
    ).to_csv(csv, index=False)
    monkeypatch.setattr(text_search, "train_lstm", fake)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cs-tune-text",
            "--stage",
            "all",
            "--trials",
            "1",
            "--data",
            str(csv),
            "--min-class-count",
            "1",
            "--report-dir",
            str(tmp_path / "reports"),
            "--no-track",
        ],
    )
    text_search.cli()
    assert outputs == [None, None, None, None]
    assert (tmp_path / "reports" / "lstm_depth.csv").is_file()


def test_suggest_config_stays_in_the_space() -> None:
    trial = optuna.trial.FixedTrial(
        {"hidden_dim": HIDDEN_CHOICES[0], "dropout": 0.3, "learning_rate": 1e-3}
    )
    config = suggest_config(trial)
    assert config.num_layers == 1
    assert config.hidden_dim in HIDDEN_CHOICES
    assert DROPOUT_RANGE[0] <= config.dropout <= DROPOUT_RANGE[1]
    assert LR_RANGE[0] <= config.learning_rate <= LR_RANGE[1]


def _reporting_fake(
    values: list[list[float]], seen: list[dict]
) -> Callable[..., dict[str, Any]]:
    """A train_lstm stand-in: trial n reports `values[n]`, one per epoch."""
    calls = iter(values)

    def fake(splits: dict, classes: list, **kwargs: object) -> dict[str, Any]:
        seen.append(splits)
        scores = next(calls)
        history = []
        for epoch, score in enumerate(scores, start=1):
            record = EpochRecord(
                epoch=epoch, train_loss=1.0, val_loss=1.0, val_metric=score, lr=1e-3
            )
            history.append(record)
            on_epoch = kwargs.get("on_epoch")
            if callable(on_epoch):
                on_epoch(record)
        result = _fake_result()
        result["history"] = history
        result["best_val_macro_f1"] = scores[-1]
        return result

    return fake


def test_pruned_trial_is_recorded_and_the_study_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict] = []
    monkeypatch.setattr(
        text_search,
        "train_lstm",
        _reporting_fake([[0.9, 0.9, 0.9], [0.1, 0.1, 0.1], [0.1, 0.1, 0.1]], seen),
    )
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=0),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=1, n_warmup_steps=0),
    )
    full = _full_splits()
    objective = make_objective(
        search_splits(full),
        label_classes(full["train"]),
        report_dir=tmp_path,
        epochs=3,
        device=CPU,
    )
    study.optimize(objective, n_trials=3)
    states = [t.state for t in study.trials]
    assert optuna.trial.TrialState.PRUNED in states
    assert optuna.trial.TrialState.FAIL not in states
    assert len(states) == 3
    assert mlflow.active_run() is None


def test_objective_never_sees_test_texts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict] = []
    monkeypatch.setattr(text_search, "train_lstm", _reporting_fake([[0.5]], seen))
    full = _full_splits()
    objective = make_objective(
        search_splits(full),
        label_classes(full["train"]),
        report_dir=tmp_path,
        epochs=1,
        device=CPU,
    )
    optuna.create_study(direction="maximize").optimize(objective, n_trials=1)
    test_texts = set(full["test"]["text"])
    for part in seen[0].values():
        assert not set(part["text"]) & test_texts


def test_run_search_writes_its_files_and_refits_on_the_full_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(text_search, "STARTUP_TRIALS", 10)
    full = _full_splits()
    result = run_search(
        full,
        label_classes(full["train"]),
        report_dir=tmp_path,
        track=False,
        trials=2,
        epochs=1,
        search_epochs=1,
        device=CPU,
    )
    for name in (
        "lstm_trials.csv",
        "lstm_best_params.json",
        "lstm_optimization_history.png",
        "lstm_param_importances.png",
    ):
        assert (tmp_path / name).is_file(), name
    assert set(result["best_params"]) == {"hidden_dim", "dropout", "learning_rate"}
    assert result["refit"]["epochs_run"] >= 1
    assert not list(tmp_path.rglob("*.pt"))


def test_search_skips_plots_with_one_completed_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict] = []
    fake = _reporting_fake([[0.5], [0.5]], seen)
    monkeypatch.setattr(text_search, "train_lstm", fake)
    full = _full_splits()
    run_search(
        full,
        label_classes(full["train"]),
        report_dir=tmp_path,
        track=False,
        trials=1,
        epochs=1,
        search_epochs=1,
        device=CPU,
    )
    assert (tmp_path / "lstm_best_params.json").is_file()
    assert not (tmp_path / "lstm_param_importances.png").exists()
    assert len(seen[-1]["train"]) == len(full["train"])
