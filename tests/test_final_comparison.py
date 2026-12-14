"""Final comparison: variants, tuned rows rebuilt from files, champion, importance."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from comparison import (
    ALL_VARIANTS,
    LR_VARIANTS,
    XGBOOST_REFERENCE,
    ComparisonProtocol,
    ScoredModel,
    Variant,
    build_variant_pipeline,
)
from config import (
    DROPPED_COLUMNS,
    ENGINEERED_FEATURES,
    RANDOM_STATE,
    split_feature_groups,
)
from final_comparison import (
    CURVE_VARIANTS,
    SERVED_XGBOOST,
    STACKED_LR_NAME,
    champion,
    final_variants,
    importance_table,
    stacked_lr_variant,
    tuned_lr_variant,
    tuned_xgboost_variant,
)
from lr_search import PRODUCTION_BASE, SearchResult, search_table, tuned_variant
from preprocessor import Preprocessor
from test_characterisation import synthetic_frame
from tune import PARAMS_FILE

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRODUCTION = next(v for v in ALL_VARIANTS if v.name == PRODUCTION_BASE)
XGB_PARAMS = {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05}


def _search(method: str, score: float, params: dict) -> SearchResult:
    return SearchResult(method, params, score, 20, 1.0, pd.DataFrame())


def _write_searches(path: Path, *results: SearchResult) -> Path:
    search_table({r.method: r for r in results}).to_csv(path, index=False)
    return path


def _write_xgb_params(report_dir: Path, arm: str = "class_weight") -> Path:
    path = report_dir / PARAMS_FILE
    path.write_text(
        json.dumps({"model": "xgboost", "params": XGB_PARAMS, "arm": arm}),
        encoding="utf-8",
    )
    return path


def test_tuned_lr_variant_round_trips_through_the_search_csv(tmp_path: Path) -> None:
    best = {
        "C": 0.019978833875428235,
        "l1_ratio": 0.13961976753478555,
        "class_weight": None,
    }
    csv = _write_searches(
        tmp_path / "lr_search.csv",
        _search("grid", 0.227, best),
        _search("random", 0.226, {"C": 0.03, "l1_ratio": 0.2, "class_weight": None}),
    )
    rebuilt = tuned_lr_variant(csv)
    assert rebuilt == tuned_variant(PRODUCTION, best)
    assert rebuilt.arm == "none"


def test_tuned_lr_variant_reads_a_balanced_class_weight(tmp_path: Path) -> None:
    best = {"C": 1.0, "l1_ratio": 0.5, "class_weight": "balanced"}
    csv = _write_searches(tmp_path / "s.csv", _search("optuna", 0.3, best))
    assert tuned_lr_variant(csv) == tuned_variant(PRODUCTION, best)


def test_tuned_lr_variant_breaks_ties_like_best_search(tmp_path: Path) -> None:
    csv = _write_searches(
        tmp_path / "s.csv",
        _search("optuna", 0.25, {"C": 5.0, "l1_ratio": 0.0, "class_weight": None}),
        _search("random", 0.25, {"C": 9.0, "l1_ratio": 0.0, "class_weight": None}),
        _search("grid", 0.25, {"C": 0.1, "l1_ratio": 1.0, "class_weight": None}),
    )
    assert dict(tuned_lr_variant(csv).params)["C"] == 0.1


def test_tuned_xgboost_variant_carries_the_json_params_and_arm(
    tmp_path: Path,
) -> None:
    variant = tuned_xgboost_variant(_write_xgb_params(tmp_path, arm="none"))
    assert variant.name == "xgboost__median__onehot__tuned"
    assert variant.model == "xgboost"
    assert variant.arm == "none"
    assert dict(variant.params) == XGB_PARAMS
    assert (variant.imputation, variant.encoding) == ("median", "onehot")


def test_final_variants_start_with_all_variants_and_hold_three_xgboost_rows(
    tmp_path: Path,
) -> None:
    _write_searches(
        tmp_path / "lr_search.csv",
        _search("grid", 0.2, {"C": 0.1, "l1_ratio": 1.0, "class_weight": None}),
    )
    _write_xgb_params(tmp_path)
    variants = final_variants(tmp_path)
    names = [v.name for v in variants]
    assert len(names) == len(set(names))
    assert names[: len(ALL_VARIANTS)] == [v.name for v in ALL_VARIANTS]
    assert names[: len(LR_VARIANTS)] == [v.name for v in LR_VARIANTS]
    assert "lr__median__onehot__tuned" in names
    assert STACKED_LR_NAME in names
    assert [v.name for v in variants if v.model == "xgboost"] == [
        XGBOOST_REFERENCE.name,
        SERVED_XGBOOST.name,
        "xgboost__median__onehot__tuned",
    ]
    assert set(CURVE_VARIANTS) <= set(names)


def test_final_variants_build_on_all_variants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reference row added to `ALL_VARIANTS` reaches the final table."""
    import final_comparison

    _write_searches(
        tmp_path / "lr_search.csv",
        _search("grid", 0.2, {"C": 0.1, "l1_ratio": 1.0, "class_weight": None}),
    )
    _write_xgb_params(tmp_path)
    extra = Variant("extra__median__onehot", "knn", "none", "median", "onehot")
    monkeypatch.setattr(final_comparison, "ALL_VARIANTS", (*ALL_VARIANTS, extra))
    assert extra.name in [v.name for v in final_variants(tmp_path)]


def test_served_variant_matches_the_served_bundle_config() -> None:
    assert SERVED_XGBOOST.model == "xgboost"
    assert SERVED_XGBOOST.arm == "none"
    assert SERVED_XGBOOST.params == ()
    assert (SERVED_XGBOOST.imputation, SERVED_XGBOOST.encoding) == (
        "median",
        "onehot",
    )


def test_champion_is_picked_by_oof_pr_auc_not_test() -> None:
    table = pd.DataFrame(
        {
            "variant": ["b", "a"],
            "oof_pr_auc": [0.20, 0.25],
            "pr_auc": [0.30, 0.22],
        }
    )
    assert champion(table) == "a"


@pytest.fixture(scope="module")
def fitted() -> tuple:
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
    pipeline = build_variant_pipeline(PRODUCTION, groups, ENGINEERED_FEATURES, 1.0)
    pipeline.fit(X_train, y_train)
    return pipeline, X_test, y_test


def test_importance_table_has_one_row_per_input_column(fitted: tuple) -> None:
    pipeline, X_test, y_test = fitted
    table = importance_table(pipeline, X_test, y_test, n_repeats=2)
    assert list(table.columns) == ["feature", "importance_mean", "importance_std"]
    assert len(table) == X_test.shape[1]
    assert set(table["feature"]) == set(X_test.columns)
    assert table["importance_mean"].is_monotonic_decreasing


def test_protocol_default_is_five_folds() -> None:
    assert ComparisonProtocol().cv_splits == 5


def test_cs_final_compare_is_declared_as_a_script() -> None:
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text("utf-8"))
    assert pyproject["project"]["scripts"]["cs-final-compare"] == "final_comparison:cli"


class _StubLoader:
    def __init__(self, n: int = 40) -> None:
        self.y = pd.Series([0, 1] * (n // 2))
        self.X = pd.DataFrame({"a": range(n)})

    def load(self) -> pd.DataFrame:
        return self.X

    def split(self, _: pd.DataFrame) -> tuple:
        return self.X, self.X, self.y, self.y

    def model_groups(self, *_: object) -> object:
        return None


def _cli_setup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, oof: dict[str, float]
) -> dict:
    import numpy as np

    import final_comparison

    _write_searches(
        tmp_path / "lr_search.csv",
        _search("grid", 0.2, {"C": 0.1, "l1_ratio": 1.0, "class_weight": None}),
    )
    _write_xgb_params(tmp_path)
    loader = _StubLoader()
    rng = np.random.default_rng(RANDOM_STATE)
    importance_for: dict = {}

    def fake_score(variants: tuple, *_: object, **__: object) -> dict:
        return {
            v.name: ScoredModel(
                {
                    "oof_pr_auc": oof[v.name],
                    "pr_auc": 1.0 - oof[v.name],
                    "threshold": 0.5,
                },
                pipeline=v.name,
                test_proba=rng.random(len(loader.y)),
            )
            for v in variants
        }

    def fake_importance(pipeline: str, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        importance_for["pipeline"] = pipeline
        return pd.DataFrame(
            {"feature": ["a"], "importance_mean": [0.1], "importance_std": [0.0]}
        )

    monkeypatch.setattr(final_comparison.DataLoader, "from_settings", lambda _: loader)
    monkeypatch.setattr(final_comparison, "score_variants", fake_score)
    monkeypatch.setattr(final_comparison, "importance_table", fake_importance)
    return importance_for


def test_cli_explains_the_oof_champion_not_the_test_winner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import final_comparison

    _write_searches(
        tmp_path / "lr_search.csv",
        _search("grid", 0.2, {"C": 0.1, "l1_ratio": 1.0, "class_weight": None}),
    )
    _write_xgb_params(tmp_path)
    all_names = [v.name for v in final_variants(tmp_path)]
    oof = {name: 0.1 for name in all_names}
    oof[SERVED_XGBOOST.name] = 0.3
    importance_for = _cli_setup(monkeypatch, tmp_path, oof)
    monkeypatch.setattr(
        "sys.argv", ["cs-final-compare", "--no-track", "--report-dir", str(tmp_path)]
    )
    final_comparison.cli()
    assert importance_for["pipeline"] == SERVED_XGBOOST.name
    table = pd.read_csv(tmp_path / "final_comparison.csv")
    assert len(table) == len(all_names)
    assert (tmp_path / "figures" / "final_roc_pr.png").is_file()


def test_cli_partial_run_keeps_the_other_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import final_comparison

    _write_searches(
        tmp_path / "lr_search.csv",
        _search("grid", 0.2, {"C": 0.1, "l1_ratio": 1.0, "class_weight": None}),
    )
    _write_xgb_params(tmp_path)
    all_names = [v.name for v in final_variants(tmp_path)]
    oof = {name: 0.1 + i / 100 for i, name in enumerate(all_names)}
    _cli_setup(monkeypatch, tmp_path, oof)
    argv = ["cs-final-compare", "--no-track", "--report-dir", str(tmp_path)]
    monkeypatch.setattr("sys.argv", argv)
    final_comparison.cli()
    oof[PRODUCTION_BASE] = 0.99
    monkeypatch.setattr("sys.argv", [*argv, "--variants", PRODUCTION_BASE])
    final_comparison.cli()
    table = pd.read_csv(tmp_path / "final_comparison.csv").set_index("variant")
    assert len(table) == len(all_names)
    assert table.loc[PRODUCTION_BASE, "oof_pr_auc"] == 0.99


def test_stacked_lr_combines_the_helpful_levers_with_the_tuned_settings(
    tmp_path: Path,
) -> None:
    csv = _write_searches(
        tmp_path / "lr_search.csv",
        _search("grid", 0.2, {"C": 0.1, "l1_ratio": 1.0, "class_weight": None}),
    )
    stacked = stacked_lr_variant(csv)
    tuned = tuned_lr_variant(csv)
    assert stacked.name == STACKED_LR_NAME
    assert (stacked.imputation, stacked.encoding) == ("zero_flag", "default_rate")
    assert (stacked.transform, stacked.selection) == ("none", "none")
    assert (stacked.arm, stacked.params) == (tuned.arm, tuned.params)
