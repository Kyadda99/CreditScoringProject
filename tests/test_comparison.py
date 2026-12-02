"""Comparison protocol: one split, one set of folds, own OOF threshold per model."""

from __future__ import annotations

import tomllib
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from comparison import (
    ALL_VARIANTS,
    LR_VARIANTS,
    XGBOOST_REFERENCE,
    ComparisonProtocol,
    Variant,
    build_variant_pipeline,
    comparison_table,
    run_comparison,
)
from config import (
    DROPPED_COLUMNS,
    ENGINEERED_FEATURES,
    RANDOM_STATE,
    FeatureGroups,
    split_feature_groups,
)
from conftest import mlflow_experiment
from grouping import DefaultRateGrouper
from preprocessing import ENCODINGS, IMPUTATIONS
from preprocessor import Preprocessor
from test_characterisation import synthetic_frame
from trainer import ModelTrainer, out_of_fold_threshold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ComparisonProtocol(cv_splits=3)

_Data = tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, FeatureGroups]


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


def _variant(name: str) -> Variant:
    return next(v for v in ALL_VARIANTS if v.name == name)


def _run(data: _Data, variants: tuple[Variant, ...], track: bool = False) -> dict:
    X_train, y_train, X_test, y_test, groups = data
    return run_comparison(
        variants,
        X_train,
        y_train,
        X_test,
        y_test,
        groups,
        features=ENGINEERED_FEATURES,
        protocol=PROTOCOL,
        track=track,
    )


def test_lr_variants_cover_every_imputation_and_encoding() -> None:
    assert {(v.imputation, v.encoding) for v in LR_VARIANTS} == set(
        product(IMPUTATIONS, ENCODINGS)
    )
    assert all(v.arm == "class_weight" for v in LR_VARIANTS)
    assert all(v.model == "logistic_regression" for v in LR_VARIANTS)
    assert ALL_VARIANTS[-1] == XGBOOST_REFERENCE


def test_every_model_uses_the_same_folds(data: _Data) -> None:
    X_train, y_train, *_ = data
    first = list(PROTOCOL.folds().split(X_train, y_train))
    second = list(PROTOCOL.folds().split(X_train, y_train))
    for (train_a, test_a), (train_b, test_b) in zip(first, second, strict=True):
        assert np.array_equal(train_a, train_b)
        assert np.array_equal(test_a, test_b)


def test_each_variant_gets_its_own_oof_threshold(data: _Data) -> None:
    X_train, y_train, _, _, groups = data
    names = (
        "lr__median__onehot",
        "lr__zero_flag__default_rate",
        XGBOOST_REFERENCE.name,
    )
    results = _run(data, tuple(_variant(name) for name in names))
    ratio = ModelTrainer.positive_ratio(y_train)
    for name in names:
        pipeline = build_variant_pipeline(
            _variant(name), groups, ENGINEERED_FEATURES, ratio
        )
        expected, _, _ = out_of_fold_threshold(
            pipeline, X_train, y_train, PROTOCOL.folds()
        )
        assert results[name]["threshold"] == pytest.approx(expected)
    assert len({results[name]["threshold"] for name in names}) == len(names)


def test_variant_pipeline_uses_the_variant_preprocessing(data: _Data) -> None:
    *_, groups = data
    pipeline = build_variant_pipeline(
        _variant("lr__mean__default_rate"), groups, ENGINEERED_FEATURES, 1.0
    )
    preprocessor = pipeline.named_steps["preprocessor"]
    steps = {name: step for name, step, _ in preprocessor.transformers}
    assert isinstance(steps["categorical"].named_steps["group"], DefaultRateGrouper)
    assert "numeric_informative" not in steps


def test_grouper_is_refitted_inside_each_fold(
    data: _Data, monkeypatch: pytest.MonkeyPatch
) -> None:
    X_train, _, X_test, _, _ = data
    sizes: list[int] = []
    original = DefaultRateGrouper.fit

    def recording_fit(self, X, y=None):  # noqa: ANN001, ANN202
        sizes.append(len(X))
        return original(self, X, y)

    monkeypatch.setattr(DefaultRateGrouper, "fit", recording_fit)
    _run(data, (_variant("lr__median__default_rate"),))

    assert sizes.count(len(X_train)) == 1
    assert len(sizes) == PROTOCOL.cv_splits + 1
    assert all(size <= len(X_train) for size in sizes)
    assert len(X_train) + len(X_test) not in sizes


def test_results_contain_the_protocol_metrics(data: _Data) -> None:
    metrics = _run(data, (_variant("lr__mean__onehot"),))["lr__mean__onehot"]
    for key in (
        "oof_pr_auc",
        "oof_roc_auc",
        "oof_cost",
        "roc_auc",
        "pr_auc",
        "recall",
        "precision",
        "threshold",
        "expected_cost",
        "fit_seconds",
        "n_columns",
    ):
        assert key in metrics


def test_comparison_table_is_sorted_by_oof_pr_auc() -> None:
    """Ranking by test PR-AUC would pick a variant on the test set."""
    variants = LR_VARIANTS[:2]
    results = {
        variants[0].name: {"pr_auc": 0.3, "oof_pr_auc": 0.1},
        variants[1].name: {"pr_auc": 0.1, "oof_pr_auc": 0.2},
    }
    table = comparison_table(results, variants)
    assert list(table["variant"]) == [variants[1].name, variants[0].name]
    assert list(table.columns[:4]) == ["variant", "model", "imputation", "encoding"]


def test_run_comparison_logs_one_run_per_variant(
    data: _Data, mlflow_backend: str, tmp_path: Path
) -> None:
    import mlflow

    experiment_id = mlflow_experiment("comparison-test", tmp_path / "artifacts")
    mlflow.set_experiment(experiment_id=experiment_id)
    _run(data, LR_VARIANTS[:2], track=True)

    runs = mlflow.search_runs(experiment_ids=[experiment_id])
    assert len(runs) == 2
    assert set(runs["params.imputation"]) == {v.imputation for v in LR_VARIANTS[:2]}
    assert "metrics.oof_pr_auc" in runs.columns
    for param in ("n_engineered", "n_features", "scale_pos_weight", "cv_splits"):
        assert f"params.{param}" in runs.columns


def test_cs_compare_is_declared_as_a_script() -> None:
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text("utf-8"))
    assert pyproject["project"]["scripts"]["cs-compare"] == "comparison:cli"
