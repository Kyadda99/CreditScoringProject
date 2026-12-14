"""kNN and tree searches, validation curves, cost timing, tree-family comparison."""

from __future__ import annotations

import logging
import tomllib
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_info

import classical_models
from classical_models import (
    CV_SPLITS,
    TREE_FAMILY,
    SearchResult,
    edge_params,
    n_jobs_timing,
    reference,
    reference_pipeline,
    search,
    tree_comparison,
    validation_curve_table,
)
from comparison import CLASSICAL_REFERENCES, ComparisonProtocol
from config import (
    DROPPED_COLUMNS,
    ENGINEERED_FEATURES,
    ID_COLUMN,
    RANDOM_STATE,
    TARGET,
    FeatureGroups,
    split_feature_groups,
)
from conftest import mlflow_experiment
from preprocessor import Preprocessor
from test_characterisation import synthetic_frame

PROJECT_ROOT = Path(__file__).resolve().parents[1]

_Data = tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, FeatureGroups]

SMALL_KNN_GRID = {
    "model__estimator__n_neighbors": [3, 7],
    "model__estimator__weights": ["uniform", "distance"],
}


@pytest.fixture(scope="module")
def data() -> _Data:
    frame, target = synthetic_frame(rows=240, seed=3)
    groups = split_feature_groups(
        Preprocessor(split_feature_groups(frame)).engineer(frame),
        dropped=DROPPED_COLUMNS,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        frame,
        pd.Series(target),
        test_size=0.25,
        stratify=target,
        random_state=RANDOM_STATE,
    )
    return X_train, y_train, X_test, y_test, groups


def _search_knn(data: _Data) -> SearchResult:
    X_train, y_train, _, _, groups = data
    return search("knn", SMALL_KNN_GRID, X_train, y_train, groups, ENGINEERED_FEATURES)


def test_reference_returns_the_family_row() -> None:
    assert reference("bagging").name == "bagging__median__onehot"
    with pytest.raises(StopIteration):
        reference("xgboost_unknown")


def test_edge_params_flags_numeric_bests_at_either_end_of_their_list() -> None:
    grid = {
        "model__max_depth": [4, 8, None],
        "model__min_samples_leaf": [1, 20, 100],
        "model__criterion": ["gini", "entropy"],
        "model__n_neighbors": [5, 51, 801],
    }
    best = {
        "model__max_depth": 8,
        "model__min_samples_leaf": 100,
        "model__criterion": "gini",
        "model__n_neighbors": 5,
    }
    assert edge_params(best, grid) == ("min_samples_leaf", "n_neighbors")


def test_edge_params_ignores_none_and_single_values() -> None:
    grid = {"model__max_depth": [4, None], "model__k": [3]}
    assert edge_params({"model__max_depth": None, "model__k": 3}, grid) == ()


def test_search_reports_parameters_at_the_grid_edge(data: _Data) -> None:
    result = _search_knn(data)
    assert result.at_edge == edge_params(result.best_params, SMALL_KNN_GRID)
    assert "n_neighbors" in result.at_edge


def test_search_returns_the_best_of_the_grid(data: _Data) -> None:
    result = _search_knn(data)
    assert len(result.cv_results) == 4
    assert result.best_score == pytest.approx(
        result.cv_results["mean_test_score"].max()
    )
    assert result.best_params["model__estimator__n_neighbors"] in (3, 7)
    assert result.best_params["model__estimator__weights"] in ("uniform", "distance")


def test_search_uses_the_shared_folds_and_is_reproducible(data: _Data) -> None:
    result = _search_knn(data)
    folds = [c for c in result.cv_results if c.startswith("split")]
    assert len(folds) == CV_SPLITS
    again = _search_knn(data)
    pd.testing.assert_series_equal(
        result.cv_results["mean_test_score"], again.cv_results["mean_test_score"]
    )


def test_search_runs_on_threads(data: _Data, monkeypatch: pytest.MonkeyPatch) -> None:
    entered: list[bool] = []
    real = classical_models.threaded

    @contextmanager
    def recording():  # noqa: ANN202
        entered.append(True)
        with real():
            yield

    monkeypatch.setattr(classical_models, "threaded", recording)
    _search_knn(data)
    assert entered


class _ThreadProbe(ClassifierMixin, BaseEstimator):
    """Records the BLAS thread pools it sees while fitting."""

    seen: list[int] = []

    def __init__(self, knob: int = 0) -> None:
        self.knob = knob

    def fit(self, X: np.ndarray, y: np.ndarray) -> _ThreadProbe:
        # BLAS only: torch's Intel OpenMP, loaded when the NN tests ran first,
        # keeps a per-thread setting that threadpoolctl cannot cap from here.
        pools = [p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"]
        _ThreadProbe.seen.append(max(pools))
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.full((len(X), 2), 0.5)


def test_search_caps_native_threads_while_folds_run_in_parallel(
    data: _Data, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Parallel folds each calling 16-thread BLAS crashed OpenBLAS (segfault)."""
    X_train, y_train, _, _, groups = data
    _ThreadProbe.seen = []

    def probe_pipeline(model, groups, features, y):  # noqa: ANN001, ANN202
        pipeline = reference_pipeline("decision_tree", groups, features, y)
        return pipeline.set_params(model=_ThreadProbe())

    monkeypatch.setattr(classical_models, "reference_pipeline", probe_pipeline)
    search(
        "knn", {"model__knob": [0, 1]}, X_train, y_train, groups, ENGINEERED_FEATURES
    )
    assert _ThreadProbe.seen
    assert set(_ThreadProbe.seen) == {1}


def test_validation_curve_table_has_one_row_per_value(data: _Data) -> None:
    X_train, y_train, _, _, groups = data
    pipeline = reference_pipeline("decision_tree", groups, ENGINEERED_FEATURES, y_train)
    table = validation_curve_table(
        pipeline, "model__min_samples_leaf", [1, 30], X_train, y_train
    )
    assert list(table.columns) == [
        "min_samples_leaf",
        "cv_pr_auc",
        "cv_pr_auc_std",
        "train_pr_auc",
        "fit_seconds",
        "score_seconds",
    ]
    assert list(table["min_samples_leaf"]) == [1, 30]
    leaf_one = table.iloc[0]
    assert leaf_one["train_pr_auc"] >= leaf_one["cv_pr_auc"]
    assert (table["fit_seconds"] > 0).all()


def test_n_jobs_timing_has_one_row_per_setting(data: _Data) -> None:
    X_train, y_train, _, _, groups = data
    pipeline = reference_pipeline("random_forest", groups, ENGINEERED_FEATURES, y_train)
    table = n_jobs_timing(pipeline, X_train, y_train)
    assert list(table["n_jobs"]) == [1, -1]
    assert (table["fit_seconds"] > 0).all()


def test_tree_comparison_holds_tree_bagging_and_forest(data: _Data) -> None:
    X_train, y_train, X_test, y_test, groups = data
    table = tree_comparison(
        X_train,
        y_train,
        X_test,
        y_test,
        groups,
        ENGINEERED_FEATURES,
        protocol=ComparisonProtocol(cv_splits=3),
        track=False,
    )
    assert set(table["variant"]) == set(TREE_FAMILY)
    assert set(table["model"]) == {"decision_tree", "bagging", "random_forest"}
    assert (table["fit_seconds"] > 0).all()
    assert (table["predict_seconds"] > 0).all()
    assert table["oof_pr_auc"].is_monotonic_decreasing


REPORTS = (
    "classical_knn_search.csv",
    "classical_tree_search.csv",
    "classical_rf_depth.csv",
    "classical_bagging_estimators.csv",
    "classical_n_jobs.csv",
    "classical_tree_comparison.csv",
    "figures/classical_rf_depth.png",
    "figures/classical_bagging_estimators.png",
)


@pytest.fixture
def small_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    frame, target = synthetic_frame(rows=400, seed=11)
    target[:60] = 1
    target[60:] = 0
    frame[TARGET] = target
    frame[ID_COLUMN] = np.arange(len(frame))

    class FakeLoader(classical_models.DataLoader):
        def load(self) -> pd.DataFrame:
            return frame

    monkeypatch.setattr(
        classical_models.DataLoader, "from_settings", lambda _: FakeLoader()
    )
    monkeypatch.setattr(classical_models, "SEARCH_FRACTION", 0.5)
    monkeypatch.setattr(classical_models, "KNN_GRID", SMALL_KNN_GRID)
    monkeypatch.setattr(
        classical_models,
        "TREE_GRID",
        {"model__max_depth": [2, 4], "model__min_samples_leaf": [5]},
    )
    monkeypatch.setattr(classical_models, "RF_DEPTHS", [2, 4])
    monkeypatch.setattr(classical_models, "BAGGING_ESTIMATORS", [1, 3])
    monkeypatch.setattr(
        classical_models, "CLI_PROTOCOL", ComparisonProtocol(cv_splits=3)
    )
    small_ensembles = tuple(
        (
            replace(v, params=(("n_estimators", 5),))
            if v.model in ("bagging", "random_forest")
            else v
        )
        for v in CLASSICAL_REFERENCES
    )
    monkeypatch.setattr(classical_models, "CLASSICAL_REFERENCES", small_ensembles)


@pytest.mark.usefixtures("small_cli")
def test_cli_no_track_writes_every_report_from_subsampled_searches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mlflow_backend: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import mlflow

    rows: list[int] = []
    real_search = classical_models.search

    def counting(model, grid, X, y, groups, features):  # noqa: ANN001, ANN202
        rows.append(len(X))
        return real_search(model, grid, X, y, groups, features)

    monkeypatch.setattr(classical_models, "search", counting)
    monkeypatch.setattr(classical_models, "MLFLOW_TRACKING_URI", mlflow_backend)
    monkeypatch.setattr(
        "sys.argv", ["cs-classical", "--no-track", "--report-dir", str(tmp_path)]
    )
    with caplog.at_level(logging.WARNING, logger="classical_models"):
        classical_models.cli()

    assert rows == [160, 160]
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("knn" in m and "n_neighbors" in m and "edge" in m for m in warnings)
    for name in REPORTS:
        assert (tmp_path / name).is_file(), name
    assert len(pd.read_csv(tmp_path / "classical_knn_search.csv")) == 4
    rf_depth = pd.read_csv(tmp_path / "classical_rf_depth.csv")
    assert list(rf_depth["max_depth"]) == [2, 4]
    bagging = pd.read_csv(tmp_path / "classical_bagging_estimators.csv")
    assert list(bagging["n_estimators"]) == [1, 3]
    assert len(pd.read_csv(tmp_path / "classical_tree_comparison.csv")) == 3
    assert (
        mlflow.get_experiment_by_name(classical_models.ML_OUTCOMES_EXPERIMENT_NAME)
        is None
    )


@pytest.mark.usefixtures("small_cli")
def test_cli_logs_the_summary_and_one_run_per_tree_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mlflow_backend: str
) -> None:
    import mlflow

    monkeypatch.setattr(classical_models, "MLFLOW_TRACKING_URI", mlflow_backend)
    experiment = mlflow_experiment(
        classical_models.ML_OUTCOMES_EXPERIMENT_NAME, tmp_path / "artifacts"
    )
    monkeypatch.setattr(
        "sys.argv", ["cs-classical", "--report-dir", str(tmp_path / "reports")]
    )
    classical_models.cli()
    runs = mlflow.search_runs([experiment])
    assert sorted(runs["tags.mlflow.runName"]) == sorted(
        [*TREE_FAMILY, "classical_models"]
    )
    summary = runs[runs["tags.mlflow.runName"] == "classical_models"].iloc[0]
    assert "metrics.knn_best_cv_pr_auc" in runs.columns
    assert "metrics.tree_best_cv_pr_auc" in runs.columns
    assert summary["params.search_fraction"] == "0.5"
    assert summary["params.knn_best_n_neighbors"] in ("3", "7")
    assert "n_neighbors" in summary["params.knn_at_edge"]
    assert "model__estimator__n_neighbors" in summary["params.knn_grid"]


def test_cs_classical_script_is_registered() -> None:
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text("utf-8"))
    assert pyproject["project"]["scripts"]["cs-classical"] == "classical_models:cli"
