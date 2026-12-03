"""KFold vs StratifiedKFold on a classifier."""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import KFold, StratifiedKFold

import cv_strategies
from config import ID_COLUMN, TARGET
from conftest import mlflow_experiment
from cv_strategies import fold_table, make_folds, summary_table
from test_characterisation import synthetic_frame

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _data(rows: int, positives: int) -> tuple[pd.DataFrame, pd.Series]:
    X = pd.DataFrame({"x": np.arange(rows, dtype=float)})
    y = np.zeros(rows, dtype=int)
    y[np.linspace(0, rows - 1, positives).astype(int)] = 1
    return X, pd.Series(y)


def _prior() -> DummyClassifier:
    return DummyClassifier(strategy="prior")


def test_make_folds_returns_shuffled_seeded_splitters() -> None:
    kfold = make_folds("kfold", seed=7)
    stratified = make_folds("stratified", seed=7)
    assert type(kfold) is KFold and type(stratified) is StratifiedKFold
    assert kfold.shuffle and kfold.random_state == 7 and kfold.n_splits == 5


def test_make_folds_rejects_an_unknown_strategy() -> None:
    with pytest.raises(ValueError, match="stratified"):
        make_folds("group", seed=1)


def test_stratified_folds_hold_the_class_rate() -> None:
    X, y = _data(200, 20)
    folds = fold_table(_prior(), X, y, "stratified", (1, 2, 3), "toy")
    assert len(folds) == 15
    assert (folds["positive_rate"] - 0.10).abs().max() <= 1 / 40
    assert list(folds.columns) == [
        "dataset",
        "strategy",
        "seed",
        "fold",
        "n_rows",
        "positive_rate",
        "pr_auc",
        "roc_auc",
    ]


def test_kfold_rate_spread_is_at_least_stratified() -> None:
    X, y = _data(200, 20)
    seeds = tuple(range(10))
    spread = {
        strategy: fold_table(_prior(), X, y, strategy, seeds, "toy")[
            "positive_rate"
        ].std()
        for strategy in ("kfold", "stratified")
    }
    assert spread["kfold"] > spread["stratified"]


def test_fold_without_positives_scores_nan_not_crash() -> None:
    X, y = _data(50, 2)
    seed = next(
        s
        for s in range(200)
        if any(
            y.iloc[test].sum() == 0 for _, test in make_folds("kfold", s).split(X, y)
        )
    )
    folds = fold_table(_prior(), X, y, "kfold", (seed,), "toy")
    empty = folds[folds["positive_rate"] == 0]
    assert len(empty) >= 1
    assert empty["roc_auc"].isna().all()
    assert empty["pr_auc"].isna().all()


def test_seeds_change_kfold_folds() -> None:
    X, y = _data(100, 10)
    first = [tuple(t) for _, t in make_folds("kfold", 1).split(X, y)]
    second = [tuple(t) for _, t in make_folds("kfold", 2).split(X, y)]
    assert first != second


def test_summary_table_one_row_per_dataset_and_strategy() -> None:
    X, y = _data(200, 20)
    folds = pd.concat(
        [
            fold_table(_prior(), X, y, strategy, (1, 2), dataset)
            for dataset in ("full", "small")
            for strategy in ("kfold", "stratified")
        ],
        ignore_index=True,
    )
    summary = summary_table(folds)
    assert len(summary) == 4
    assert list(summary.columns) == [
        "dataset",
        "strategy",
        "n_folds",
        "positive_rate_mean",
        "positive_rate_std",
        "positive_rate_min",
        "positive_rate_max",
        "pr_auc_mean",
        "pr_auc_std",
        "roc_auc_mean",
        "roc_auc_std",
    ]
    assert (summary["n_folds"] == 10).all()


@pytest.fixture
def small_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    frame, target = synthetic_frame(rows=400, seed=11)
    target[:40] = 1
    target[40:] = 0
    frame[TARGET] = target
    frame[ID_COLUMN] = np.arange(len(frame))

    class FakeLoader(cv_strategies.DataLoader):
        def load(self) -> pd.DataFrame:
            return frame

    monkeypatch.setattr(
        cv_strategies.DataLoader, "from_settings", lambda _: FakeLoader()
    )
    monkeypatch.setattr(cv_strategies, "SMALL_ROWS", 150)
    monkeypatch.setattr(cv_strategies, "FULL_SEEDS", (1, 2))
    monkeypatch.setattr(cv_strategies, "SMALL_SEEDS", (1, 2))


@pytest.mark.usefixtures("small_cli")
def test_cli_writes_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "sys.argv", ["cs-cv-compare", "--no-track", "--report-dir", str(tmp_path)]
    )
    cv_strategies.cli()
    for name in (
        "cv_strategies_folds.csv",
        "cv_strategies.csv",
        "figures/cv_strategies.png",
    ):
        assert (tmp_path / name).is_file(), name
    summary = pd.read_csv(tmp_path / "cv_strategies.csv")
    assert len(summary) == 4
    small = pd.read_csv(tmp_path / "cv_strategies_folds.csv").query(
        "dataset == 'small'"
    )
    assert small.groupby(["strategy", "seed"])["n_rows"].sum().eq(150).all()


@pytest.mark.usefixtures("small_cli")
def test_cli_logs_the_summary_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mlflow_backend: str
) -> None:
    import mlflow

    monkeypatch.setattr(cv_strategies, "MLFLOW_TRACKING_URI", mlflow_backend)
    experiment = mlflow_experiment(
        cv_strategies.ML_OUTCOMES_EXPERIMENT_NAME, tmp_path / "artifacts"
    )
    monkeypatch.setattr(
        "sys.argv", ["cs-cv-compare", "--report-dir", str(tmp_path / "reports")]
    )
    cv_strategies.cli()
    runs = mlflow.search_runs([experiment])
    assert list(runs["tags.mlflow.runName"]) == ["cv_strategies"]
    assert "metrics.small__kfold__positive_rate_std" in runs.columns


def test_cs_cv_compare_script_is_registered() -> None:
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text("utf-8"))
    assert pyproject["project"]["scripts"]["cs-cv-compare"] == "cv_strategies:cli"
