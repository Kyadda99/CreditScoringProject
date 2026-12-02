"""LR hyperparameter search: grid vs random, tuned variant, coefficient table."""

from __future__ import annotations

import tomllib
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

import lr_search
from comparison import ALL_VARIANTS, build_variant_pipeline
from config import (
    DROPPED_COLUMNS,
    ENGINEERED_FEATURES,
    RANDOM_STATE,
    FeatureGroups,
    split_feature_groups,
)
from lr_search import (
    GRID_SPACE,
    PRODUCTION_BASE,
    RANDOM_ITERATIONS,
    RANDOM_SPACE,
    SEARCH_SOLVER,
    SearchResult,
    best_search,
    coefficient_table,
    run_searches,
    search_pipeline,
    search_table,
    tuned_variant,
)
from preprocessor import Preprocessor
from test_characterisation import synthetic_frame

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SMALL_GRID = {"model__C": [0.1, 1.0], "model__class_weight": [None, "balanced"]}
SMALL_RANDOM = {"model__C": [0.05, 0.5, 5.0], "model__class_weight": [None]}


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, pd.Series, FeatureGroups]:
    frame, target = synthetic_frame(rows=240, seed=3)
    groups = split_feature_groups(
        Preprocessor(split_feature_groups(frame)).engineer(frame),
        dropped=DROPPED_COLUMNS,
    )
    return frame, pd.Series(target), groups


def _base():  # noqa: ANN202
    return next(v for v in ALL_VARIANTS if v.name == PRODUCTION_BASE)


def _searches(data: tuple) -> dict[str, SearchResult]:
    X, y, groups = data
    pipeline = search_pipeline(_base(), groups, ENGINEERED_FEATURES, 1.0)
    return run_searches(
        X,
        y,
        pipeline,
        grid=SMALL_GRID,
        random_space=SMALL_RANDOM,
        n_iter=3,
        cv_splits=3,
        n_jobs=1,
    )


def test_spaces_cover_c_penalty_and_class_weight() -> None:
    keys = {"model__C", "model__l1_ratio", "model__class_weight"}
    assert set(GRID_SPACE) == keys
    assert set(RANDOM_SPACE) == keys
    assert len(list(product(*GRID_SPACE.values()))) == 20
    assert RANDOM_ITERATIONS == 20
    assert {0.0, 1.0} <= set(GRID_SPACE["model__l1_ratio"])
    l1 = RANDOM_SPACE["model__l1_ratio"]
    if isinstance(l1, list):
        assert {0.0, 1.0} <= set(l1)
    else:
        assert l1.ppf(0.0) == 0.0 and l1.ppf(1.0) == 1.0


def test_run_searches_returns_both_methods(data: tuple) -> None:
    results = _searches(data)
    assert set(results) == {"grid", "random"}
    assert results["grid"].n_candidates == 4
    assert results["random"].n_candidates == 3
    for result in results.values():
        assert not any(key.startswith("model__") for key in result.best_params)
        assert 0.0 <= result.best_score <= 1.0
        assert len(result.cv_results) == result.n_candidates


def test_searches_use_stratified_seeded_folds(
    data: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, dict] = {}
    for name in ("GridSearchCV", "RandomizedSearchCV"):
        original = getattr(lr_search, name)

        def recording(
            *args: object,
            _name: str = name,
            _original: type = original,
            **kwargs: object,
        ) -> object:
            seen[_name] = kwargs
            return _original(*args, **kwargs)

        monkeypatch.setattr(lr_search, name, recording)
    _searches(data)
    for kwargs in seen.values():
        cv = kwargs["cv"]
        assert isinstance(cv, StratifiedKFold)
        assert cv.shuffle is True and cv.random_state == RANDOM_STATE
        assert kwargs["scoring"] == "average_precision"
    assert seen["RandomizedSearchCV"]["random_state"] == RANDOM_STATE


def test_random_search_is_reproducible(data: tuple) -> None:
    X, y, groups = data
    pipeline = search_pipeline(_base(), groups, ENGINEERED_FEATURES, 1.0)
    space = {"model__C": RANDOM_SPACE["model__C"], "model__class_weight": [None]}
    first = run_searches(
        X,
        y,
        pipeline,
        grid=SMALL_GRID,
        random_space=space,
        n_iter=3,
        cv_splits=3,
        n_jobs=1,
    )
    second = run_searches(
        X,
        y,
        pipeline,
        grid=SMALL_GRID,
        random_space=space,
        n_iter=3,
        cv_splits=3,
        n_jobs=1,
    )
    assert first["random"].best_params == second["random"].best_params


def _result(method: str, score: float) -> SearchResult:
    return SearchResult(method, {"C": 1.0}, score, 1, 0.0, pd.DataFrame())


def test_best_search_prefers_grid_on_tie() -> None:
    assert (
        best_search(
            {"random": _result("random", 0.3), "grid": _result("grid", 0.3)}
        ).method
        == "grid"
    )
    assert (
        best_search(
            {"grid": _result("grid", 0.2), "random": _result("random", 0.3)}
        ).method
        == "random"
    )


def test_tuned_variant_maps_class_weight_to_the_arm() -> None:
    base = _base()
    balanced = tuned_variant(
        base, {"C": 0.1, "l1_ratio": 1.0, "class_weight": "balanced"}
    )
    unweighted = tuned_variant(base, {"C": 0.1, "l1_ratio": 0.0, "class_weight": None})
    assert balanced.arm == "class_weight"
    assert unweighted.arm == "none"
    params = dict(balanced.params)
    assert params["C"] == 0.1
    assert params["solver"] == SEARCH_SOLVER
    assert "class_weight" not in params
    assert balanced.name == f"{base.name}__tuned"
    assert (balanced.imputation, balanced.transform) == (
        base.imputation,
        base.transform,
    )


def test_search_table_has_one_row_per_method(data: tuple) -> None:
    table = search_table(_searches(data))
    assert list(table["method"]) == ["grid", "random"]
    assert list(table.columns) == [
        "method",
        "best_score",
        "C",
        "l1_ratio",
        "class_weight",
        "n_candidates",
        "seconds",
    ]


def _fitted(data: tuple, selection: str = "none"):  # noqa: ANN202
    X, y, groups = data
    base = _base()
    variant = type(base)(
        base.name,
        base.model,
        base.arm,
        base.imputation,
        base.encoding,
        selection=selection,
    )
    return build_variant_pipeline(variant, groups, ENGINEERED_FEATURES, 1.0).fit(X, y)


def test_coefficient_table_matches_the_fitted_model(data: tuple) -> None:
    fitted = _fitted(data)
    model = fitted.named_steps["model"]
    table = coefficient_table(fitted)
    assert list(table.columns) == ["feature", "coefficient", "odds_ratio"]
    assert len(table) == model.n_features_in_ + 1
    assert table.loc[0, "feature"] == "intercept"
    assert table.loc[0, "coefficient"] == pytest.approx(model.intercept_[0])
    assert np.allclose(table["odds_ratio"], np.exp(table["coefficient"]))
    magnitudes = table["coefficient"].abs().to_numpy()[1:]
    assert (np.diff(magnitudes) <= 0).all()
    assert set(table["feature"][1:]) == set(fitted[:-1].get_feature_names_out())


def test_coefficient_table_follows_selection(data: tuple) -> None:
    fitted = _fitted(data, selection="significance")
    support = fitted.named_steps["select"].support_
    assert len(coefficient_table(fitted)) == support.sum() + 1


def test_cs_tune_lr_is_declared_as_a_script() -> None:
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text("utf-8"))
    assert pyproject["project"]["scripts"]["cs-tune-lr"] == "lr_search:cli"


def test_searches_run_on_a_thread_pool(
    data: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    backends: list[str] = []
    original = lr_search.parallel_config

    def recording(*args: object, **kwargs: object) -> object:
        backends.append(kwargs.get("backend"))
        return original(*args, **kwargs)

    monkeypatch.setattr(lr_search, "parallel_config", recording)
    _searches(data)
    assert backends == ["threading", "threading"]
