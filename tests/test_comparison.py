"""Comparison protocol: one split, one set of folds, own OOF threshold per model."""

from __future__ import annotations

import tomllib
from contextlib import contextmanager
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from comparison import (
    ALL_VARIANTS,
    CLASSICAL_REFERENCES,
    IMPUTATION_ENCODING_VARIANTS,
    LR_VARIANTS,
    TABLE_COLUMNS,
    TRANSFORM_SELECTION_VARIANTS,
    XGBOOST_REFERENCE,
    ComparisonProtocol,
    Variant,
    build_variant_pipeline,
    comparison_table,
    merge_table,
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
from selection import SignificanceSelector
from test_characterisation import synthetic_frame
from trainer import ModelTrainer, out_of_fold_threshold
from transforms import BoxCoxYeoJohnson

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


def test_imputation_encoding_variants_cover_every_combination() -> None:
    assert {(v.imputation, v.encoding) for v in IMPUTATION_ENCODING_VARIANTS} == set(
        product(IMPUTATIONS, ENCODINGS)
    )
    assert all(v.arm == "class_weight" for v in LR_VARIANTS)
    assert all(v.model == "logistic_regression" for v in LR_VARIANTS)
    assert ALL_VARIANTS[-1] == XGBOOST_REFERENCE


def test_transform_selection_variants_change_one_factor_from_production() -> None:
    for variant in TRANSFORM_SELECTION_VARIANTS:
        assert (variant.imputation, variant.encoding) == ("median", "onehot")
        assert variant.arm == "class_weight"
    assert {(v.transform, v.selection) for v in TRANSFORM_SELECTION_VARIANTS} == {
        ("boxcox", "none"),
        ("none", "significance"),
        ("boxcox", "significance"),
    }
    assert LR_VARIANTS == (*IMPUTATION_ENCODING_VARIANTS, *TRANSFORM_SELECTION_VARIANTS)


def test_all_variants_include_the_classical_references() -> None:
    names = {v.name for v in ALL_VARIANTS}
    assert {
        "knn__median__onehot",
        "decision_tree__median__onehot",
        "bagging__median__onehot",
        "random_forest__median__onehot",
    } <= names
    assert {v.name for v in CLASSICAL_REFERENCES} <= names
    assert ALL_VARIANTS[-1] == XGBOOST_REFERENCE


def test_classical_references_use_the_production_preprocessing() -> None:
    for variant in CLASSICAL_REFERENCES:
        assert (variant.imputation, variant.encoding) == ("median", "onehot")
        assert variant.name == f"{variant.model}__median__onehot"
    arms = {v.model: v.arm for v in CLASSICAL_REFERENCES}
    assert arms == {
        "knn": "none",
        "decision_tree": "class_weight",
        "bagging": "class_weight",
        "random_forest": "class_weight",
    }


def test_variant_names_are_unique() -> None:
    assert len({v.name for v in ALL_VARIANTS}) == len(ALL_VARIANTS)


def test_variant_params_reach_the_model_step(data: _Data) -> None:
    *_, groups = data
    variant = Variant(
        "x",
        "logistic_regression",
        "class_weight",
        "median",
        "onehot",
        params=(("C", 0.01),),
    )
    pipeline = build_variant_pipeline(variant, groups, ENGINEERED_FEATURES, 1.0)
    assert pipeline.named_steps["model"].C == 0.01


def test_n_columns_counts_columns_after_selection(data: _Data) -> None:
    X_train, y_train, X_test, y_test, groups = data
    variant = _variant("lr__median__onehot__select")
    pipeline = build_variant_pipeline(
        variant, groups, ENGINEERED_FEATURES, ModelTrainer.positive_ratio(y_train)
    )
    scored = PROTOCOL.fit_and_score(pipeline, X_train, y_train, X_test, y_test)
    fitted = scored.pipeline
    width = len(fitted.named_steps["preprocessor"].get_feature_names_out())
    assert scored.metrics["n_columns"] == fitted.named_steps["model"].n_features_in_
    assert scored.metrics["n_columns"] <= width


def test_fit_and_score_keeps_pipeline_and_test_proba(data: _Data) -> None:
    X_train, y_train, X_test, y_test, groups = data
    pipeline = build_variant_pipeline(
        _variant("lr__median__onehot"), groups, ENGINEERED_FEATURES, 1.0
    )
    scored = PROTOCOL.fit_and_score(pipeline, X_train, y_train, X_test, y_test)
    assert len(scored.test_proba) == len(X_test)
    assert np.allclose(scored.pipeline.predict_proba(X_test)[:, 1], scored.test_proba)


def test_new_steps_are_refitted_inside_each_fold(
    data: _Data, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = {"power": 0, "select": 0}
    power_fit, select_fit = BoxCoxYeoJohnson.fit, SignificanceSelector.fit

    def counting_power(self, X, y=None):  # noqa: ANN001, ANN202
        calls["power"] += 1
        return power_fit(self, X, y)

    def counting_select(self, X, y=None):  # noqa: ANN001, ANN202
        calls["select"] += 1
        return select_fit(self, X, y)

    monkeypatch.setattr(BoxCoxYeoJohnson, "fit", counting_power)
    monkeypatch.setattr(SignificanceSelector, "fit", counting_select)
    _run(data, (_variant("lr__median__onehot__boxcox__select"),))
    # The numeric and the informative-missing branch each hold a power step.
    expected_fits = PROTOCOL.cv_splits + 1
    assert calls["select"] == expected_fits
    assert calls["power"] % expected_fits == 0 and calls["power"] > 0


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
        "predict_seconds",
        "n_columns",
    ):
        assert key in metrics


def test_score_variants_runs_on_threads(
    data: _Data, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bagging and kNN parallelise through joblib, whose processes die here."""
    import comparison

    entered: list[bool] = []
    real = comparison.threaded

    @contextmanager
    def recording():  # noqa: ANN202
        entered.append(True)
        with real():
            yield

    monkeypatch.setattr(comparison, "threaded", recording)
    _run(data, (_variant("lr__mean__onehot"),))
    assert entered == [True]


def test_comparison_table_has_timing_columns() -> None:
    name = LR_VARIANTS[0].name
    table = comparison_table(
        {name: {"oof_pr_auc": 0.2, "fit_seconds": 3.0, "predict_seconds": 0.4}},
        (LR_VARIANTS[0],),
    )
    assert {"fit_seconds", "predict_seconds"} <= set(table.columns)
    assert table.loc[0, "predict_seconds"] == 0.4


def test_protocol_scores_a_subsampled_knn_pipeline_after_smote(data: _Data) -> None:
    """The kNN wrapper must work behind SMOTE and report its input width."""
    X_train, y_train, X_test, y_test, groups = data
    trainer = ModelTrainer(Preprocessor(groups, ENGINEERED_FEATURES), track=False)
    pipeline = trainer.pipeline_for("knn", "resample", trainer.positive_ratio(y_train))
    scored = PROTOCOL.fit_and_score(pipeline, X_train, y_train, X_test, y_test)
    width = (
        scored.pipeline.named_steps["preprocessor"]
        .transform(scored.pipeline.named_steps["features"].transform(X_test))
        .shape[1]
    )
    assert scored.metrics["n_columns"] == width
    assert 0.0 <= scored.metrics["pr_auc"] <= 1.0


def test_comparison_table_is_sorted_by_oof_pr_auc() -> None:
    """Ranking by test PR-AUC would pick a variant on the test set."""
    variants = LR_VARIANTS[:2]
    results = {
        variants[0].name: {"pr_auc": 0.3, "oof_pr_auc": 0.1},
        variants[1].name: {"pr_auc": 0.1, "oof_pr_auc": 0.2},
    }
    table = comparison_table(results, variants)
    assert list(table["variant"]) == [variants[1].name, variants[0].name]
    assert list(table.columns[:6]) == [
        "variant",
        "model",
        "imputation",
        "encoding",
        "transform",
        "selection",
    ]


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


def test_variant_params_are_logged(
    data: _Data, mlflow_backend: str, tmp_path: Path
) -> None:
    import mlflow

    experiment_id = mlflow_experiment("variant-params-test", tmp_path / "artifacts")
    mlflow.set_experiment(experiment_id=experiment_id)
    variant = Variant(
        "lr__c",
        "logistic_regression",
        "class_weight",
        "median",
        "onehot",
        transform="boxcox",
        params=(("C", 0.01),),
    )
    _run(data, (variant,), track=True)
    run = mlflow.search_runs(experiment_ids=[experiment_id]).iloc[0]
    assert run["params.C"] == "0.01"
    assert run["params.transform"] == "boxcox"
    assert run["params.selection"] == "none"


def test_cs_compare_is_declared_as_a_script() -> None:
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text("utf-8"))
    assert pyproject["project"]["scripts"]["cs-compare"] == "comparison:cli"


def _table(rows: dict[str, float]) -> pd.DataFrame:
    return comparison_table(
        {name: {"oof_pr_auc": score} for name, score in rows.items()},
        tuple(v for v in ALL_VARIANTS if v.name in rows),
    )


def test_merge_table_replaces_only_rescored_rows(tmp_path: Path) -> None:
    a, b, c = (v.name for v in LR_VARIANTS[:3])
    path = tmp_path / "table.csv"
    _table({a: 0.1, b: 0.2, c: 0.3}).to_csv(path, index=False)
    merged = merge_table(path, _table({b: 0.5}), known={a, b, c})
    assert list(merged["variant"]) == [b, c, a]
    assert merged.set_index("variant").loc[b, "oof_pr_auc"] == 0.5
    assert list(merged.columns) == list(TABLE_COLUMNS)


def test_merge_table_accepts_a_table_without_timing_columns(tmp_path: Path) -> None:
    """Tables written before the timing columns existed still merge."""
    a, b = (v.name for v in LR_VARIANTS[:2])
    path = tmp_path / "table.csv"
    _table({a: 0.1}).drop(columns=["fit_seconds", "predict_seconds"]).to_csv(
        path, index=False
    )
    merged = merge_table(path, _table({b: 0.2}), known={a, b})
    assert list(merged.columns) == list(TABLE_COLUMNS)
    assert pd.isna(merged.set_index("variant").loc[a, "predict_seconds"])


def test_merge_table_without_existing_file_returns_new(tmp_path: Path) -> None:
    new = _table({LR_VARIANTS[0].name: 0.1})
    merged = merge_table(tmp_path / "missing.csv", new, known=set(new["variant"]))
    pd.testing.assert_frame_equal(merged, new)


def test_merge_table_drops_rows_of_unknown_variants(tmp_path: Path) -> None:
    a, b = (v.name for v in LR_VARIANTS[:2])
    path = tmp_path / "table.csv"
    stale = _table({a: 0.1})
    stale.loc[len(stale)] = {
        **stale.iloc[0].to_dict(),
        "variant": "lr__gone",
        "oof_pr_auc": 0.9,
    }
    stale.to_csv(path, index=False)
    merged = merge_table(path, _table({b: 0.2}), known={a, b})
    assert list(merged["variant"]) == [b, a]


def test_cs_compare_refuses_no_engineered_into_the_default_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import comparison

    monkeypatch.setattr("sys.argv", ["cs-compare", "--no-engineered", "--no-track"])
    monkeypatch.setattr(
        comparison.DataLoader,
        "from_settings",
        lambda _: pytest.fail("must refuse before loading data"),
    )
    with pytest.raises(SystemExit):
        comparison.cli()
