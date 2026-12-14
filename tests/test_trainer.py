"""ModelTrainer contract: grid, champion and threshold."""

from __future__ import annotations

from contextlib import contextmanager

import pandas as pd
import pytest

from config import DROPPED_COLUMNS, split_feature_groups
from preprocessor import Preprocessor
from test_characterisation import synthetic_frame
from trainer import ModelTrainer

_Fixture = tuple[ModelTrainer, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]

_METRIC_KEYS = (
    "roc_auc",
    "pr_auc",
    "precision",
    "recall",
    "f1",
    "threshold",
    "expected_cost",
    "fit_seconds",
    "predict_seconds",
)


@pytest.fixture(scope="module")
def trainer_and_data() -> _Fixture:
    frame, target = synthetic_frame(rows=120)
    groups = split_feature_groups(
        Preprocessor(split_feature_groups(frame)).engineer(frame),
        dropped=DROPPED_COLUMNS,
    )
    trainer = ModelTrainer(
        Preprocessor(groups),
        models=("logistic_regression",),
        arms=("none", "class_weight"),
        cv_splits=2,
        track=False,
    )
    half = len(frame) // 2
    return (
        trainer,
        frame.iloc[:half],
        pd.Series(target[:half]),
        frame.iloc[half:],
        pd.Series(target[half:]),
    )


def test_positive_ratio_is_negatives_over_positives() -> None:
    frame, _ = synthetic_frame(rows=20)
    trainer = ModelTrainer(Preprocessor(split_feature_groups(frame)))
    assert trainer.positive_ratio(pd.Series([0, 0, 0, 1])) == pytest.approx(3.0)


def test_run_grid_returns_one_entry_per_cell(trainer_and_data: _Fixture) -> None:
    trainer, X_train, y_train, X_test, y_test = trainer_and_data
    results = trainer.run_grid(X_train, y_train, X_test, y_test)
    assert set(results) == {
        ("logistic_regression", "none"),
        ("logistic_regression", "class_weight"),
    }
    for metrics in results.values():
        assert {"roc_auc", "pr_auc", "recall", "threshold"} <= set(metrics)


def test_run_grid_records_fit_and_predict_seconds(
    trainer_and_data: _Fixture,
) -> None:
    trainer, X_train, y_train, X_test, y_test = trainer_and_data
    results = trainer.run_grid(X_train, y_train, X_test, y_test)
    for metrics in results.values():
        assert metrics["fit_seconds"] >= 0.0
        assert metrics["predict_seconds"] >= 0.0


def test_run_grid_runs_on_threads(
    trainer_and_data: _Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bagging and kNN parallelise through joblib, whose processes die here."""
    import trainer as trainer_module

    entered: list[bool] = []

    @contextmanager
    def recording():  # noqa: ANN202
        entered.append(True)
        yield

    monkeypatch.setattr(trainer_module, "threaded", recording)
    trainer, X_train, y_train, X_test, y_test = trainer_and_data
    trainer.run_grid(X_train, y_train, X_test, y_test)
    assert entered == [True]


def test_fit_champion_runs_on_threads(
    trainer_and_data: _Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bagging or kNN champion must not start joblib worker processes."""
    import trainer as trainer_module

    entered: list[bool] = []
    real = trainer_module.threaded

    @contextmanager
    def recording():  # noqa: ANN202
        entered.append(True)
        with real():
            yield

    monkeypatch.setattr(trainer_module, "threaded", recording)
    trainer, X_train, y_train, X_test, y_test = trainer_and_data
    trainer.fit_champion(
        X_train, y_train, X_test, y_test, "logistic_regression", "none"
    )
    assert entered == [True]


def test_comparison_table_has_timing_columns(trainer_and_data: _Fixture) -> None:
    trainer = trainer_and_data[0]
    results = {
        ("a", "none"): {
            **{c: 0.1 for c in _METRIC_KEYS},
            "fit_seconds": 2.0,
            "predict_seconds": 0.5,
        }
    }
    table = trainer.comparison_table(results)
    assert list(table.columns[-2:]) == ["fit_seconds", "predict_seconds"]
    assert table.loc[0, "predict_seconds"] == 0.5


def test_comparison_table_is_sorted_by_pr_auc(trainer_and_data: _Fixture) -> None:
    trainer = trainer_and_data[0]
    results = {
        ("a", "none"): {c: 0.1 for c in _METRIC_KEYS},
        ("b", "none"): {c: 0.2 for c in _METRIC_KEYS},
    }
    table = trainer.comparison_table(results)
    assert table.iloc[0]["model"] == "b"


def test_select_champion_picks_highest_pr_auc(trainer_and_data: _Fixture) -> None:
    trainer = trainer_and_data[0]
    results = {
        ("a", "none"): {"pr_auc": 0.10},
        ("b", "resample"): {"pr_auc": 0.30},
    }
    assert trainer.select_champion(results) == ("b", "resample")


def test_fit_champion_threshold_comes_from_out_of_fold_predictions(
    trainer_and_data: _Fixture,
) -> None:
    trainer, X_train, y_train, X_test, y_test = trainer_and_data
    pipeline, threshold, metrics = trainer.fit_champion(
        X_train, y_train, X_test, y_test, "logistic_regression", "none"
    )
    assert 0.0 <= threshold <= 1.0
    assert metrics["threshold"] == pytest.approx(threshold)
    assert hasattr(pipeline, "predict_proba")


def test_accepted_names_are_derived_from_the_strategy_registries() -> None:
    """A new strategy is accepted by `--models` / `CS_MODELS` by itself.

    The default grid is `strategies.DEFAULT_MODELS`, a subset.
    """
    from strategies import ESTIMATOR_STRATEGIES, IMBALANCE_STRATEGIES
    from trainer import ALL_ARMS, ALL_MODELS

    assert ALL_MODELS == tuple(ESTIMATOR_STRATEGIES)
    assert ALL_ARMS == tuple(IMBALANCE_STRATEGIES)


def test_default_trainer_runs_only_the_default_models() -> None:
    from strategies import DEFAULT_MODELS

    frame, _ = synthetic_frame(rows=20)
    trainer = ModelTrainer(Preprocessor(split_feature_groups(frame)))
    assert trainer.models == DEFAULT_MODELS


def test_from_settings_maps_every_field() -> None:
    from settings import TrainingSettings

    frame, _ = synthetic_frame(rows=20)
    settings = TrainingSettings(models=("xgboost",), arms=("none",), cv_splits=3)
    trainer = ModelTrainer.from_settings(
        settings, Preprocessor(split_feature_groups(frame))
    )
    assert trainer.models == ("xgboost",)
    assert trainer.arms == ("none",)
    assert trainer.cv_splits == 3


def test_run_params_take_the_weight_from_the_strategy_not_a_string() -> None:
    """A weighted arm must reach the run record from the same decision as the model."""
    frame, _ = synthetic_frame(rows=20)
    trainer = ModelTrainer(Preprocessor(split_feature_groups(frame)))

    weighted = trainer.run_params("xgboost", "class_weight", 11.39)
    plain = trainer.run_params("xgboost", "none", 11.39)
    resampled = trainer.run_params("xgboost", "resample", 11.39)

    assert weighted["scale_pos_weight"] == pytest.approx(11.39)
    assert plain["scale_pos_weight"] == pytest.approx(1.0)
    assert resampled["scale_pos_weight"] == pytest.approx(1.0)


def test_stratified_folds_are_seeded_and_shuffled() -> None:
    from config import RANDOM_STATE
    from trainer import stratified_folds

    cv = stratified_folds(4)
    assert cv.n_splits == 4
    assert cv.shuffle is True
    assert cv.random_state == RANDOM_STATE


def test_out_of_fold_threshold_matches_manual_computation(
    trainer_and_data: _Fixture,
) -> None:
    import numpy as np
    from sklearn.base import clone
    from sklearn.model_selection import cross_val_predict

    from evaluation import choose_threshold
    from trainer import out_of_fold_threshold, stratified_folds

    trainer, X_train, y_train, _, _ = trainer_and_data
    pipeline = trainer.pipeline_for("logistic_regression", "none", 1.0)
    expected_proba = cross_val_predict(
        clone(pipeline),
        X_train,
        y_train,
        cv=stratified_folds(3),
        method="predict_proba",
    )[:, 1]
    expected_threshold, expected_cost = choose_threshold(
        y_train.to_numpy(), expected_proba
    )

    threshold, cost, oof_proba = out_of_fold_threshold(
        pipeline, X_train, y_train, stratified_folds(3)
    )

    assert threshold == pytest.approx(expected_threshold)
    assert cost == pytest.approx(expected_cost)
    assert len(oof_proba) == len(X_train)
    assert np.allclose(oof_proba, expected_proba)


def test_threaded_selects_the_threading_backend() -> None:
    from joblib.parallel import ThreadingBackend, get_active_backend

    from trainer import threaded

    with threaded():
        backend, _ = get_active_backend()
    assert isinstance(backend, ThreadingBackend)
