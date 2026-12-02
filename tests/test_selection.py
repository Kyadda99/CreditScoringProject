"""SignificanceSelector: drop columns with a large Wald p-value, learned on fit rows."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from selection import SignificanceSelector

ROWS = 2000


def _data(seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(ROWS, 6))
    logit = 1.5 * X[:, 0] - 1.0 * X[:, 1]
    y = (rng.random(ROWS) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, y


def test_informative_columns_kept_noise_dropped() -> None:
    X, y = _data()
    selector = SignificanceSelector().fit(X, y)
    assert selector.support_[:2].all()
    assert (~selector.support_[2:]).sum() >= 3


def test_transform_keeps_only_supported_columns() -> None:
    X, y = _data()
    selector = SignificanceSelector().fit(X, y)
    names = [f"c{j}" for j in range(X.shape[1])]
    assert selector.transform(X).shape[1] == selector.support_.sum()
    kept = [n for n, keep in zip(names, selector.support_, strict=True) if keep]
    assert list(selector.get_feature_names_out(names)) == kept


def test_selector_learns_only_from_fit_rows() -> None:
    X, y = _data()
    X = X.copy()
    X[1000:, 0] = np.random.default_rng(1).permutation(X[1000:, 0])
    first_half = SignificanceSelector().fit(X[:1000], y[:1000])
    second_half = SignificanceSelector().fit(X[1000:], y[1000:])
    assert second_half.pvalues_[0] > first_half.pvalues_[0]


def test_selector_tolerates_collinear_and_constant_columns() -> None:
    X, y = _data()
    X = np.column_stack([X, X[:, 0], np.ones(ROWS)])
    selector = SignificanceSelector().fit(X, y)
    assert np.isfinite(selector.pvalues_).all()
    assert not selector.support_[-1]


def test_selector_tolerates_perfect_separation() -> None:
    X, y = _data()
    selector = SignificanceSelector().fit(np.column_stack([X, y]), y)
    assert selector.support_.sum() >= 1


def test_selector_keeps_at_least_one_column() -> None:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(ROWS, 4))
    y = (rng.random(ROWS) < 0.3).astype(int)
    selector = SignificanceSelector(alpha=1e-12).fit(X, y)
    assert selector.support_.sum() == 1
    assert selector.support_[np.argmin(selector.pvalues_)]


def test_fit_without_target_raises() -> None:
    X, _ = _data()
    with pytest.raises(ValueError, match="target"):
        SignificanceSelector().fit(X)


def test_alpha_changes_the_cut() -> None:
    X, y = _data()
    loose = SignificanceSelector(alpha=0.5).fit(X, y).support_.sum()
    strict = SignificanceSelector(alpha=0.01).fit(X, y).support_.sum()
    assert loose >= strict


def test_aliased_column_gets_p_value_one() -> None:
    """A column that is an exact combination of others cannot be estimated."""
    X, y = _data()
    X = np.column_stack([X, X[:, 0] + X[:, 1]])
    selector = SignificanceSelector().fit(X, y)
    aliased = [j for j in (0, 1, 6) if selector.pvalues_[j] == 1.0]
    assert len(aliased) == 1
    assert not selector.support_[aliased[0]]
    assert selector.support_[[j for j in (0, 1, 6) if j not in aliased]].all()


def test_constant_column_never_takes_the_intercept_role() -> None:
    X, y = _data()
    X = np.column_stack([np.full(ROWS, 5.0), X])
    selector = SignificanceSelector().fit(X, y)
    assert selector.pvalues_[0] == 1.0
    assert not selector.support_[0]


def test_dummies_summing_to_one_lose_exactly_one_level() -> None:
    rng = np.random.default_rng(5)
    level = rng.integers(0, 3, size=ROWS)
    dummies = np.eye(3)[level]
    rate = np.array([0.1, 0.3, 0.6])[level]
    y = (rng.random(ROWS) < rate).astype(int)
    selector = SignificanceSelector().fit(dummies, y)
    assert (selector.pvalues_ == 1.0).sum() == 1


def _unbalanced_categorical() -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(11)
    level = rng.choice(["a", "b", "tiny"], size=ROWS, p=[0.7, 0.28, 0.02])
    rate = np.where(level == "b", 0.35, 0.15)
    y = (rng.random(ROWS) < rate).astype(int)
    frame = pd.DataFrame(
        {
            f"categorical__ORG_{v}": (level == v).astype(float)
            for v in ("a", "b", "tiny")
        }
    )
    frame["numeric__x"] = rng.normal(size=ROWS)
    return frame, y


def test_most_frequent_level_is_the_reference() -> None:
    frame, y = _unbalanced_categorical()
    selector = SignificanceSelector(categorical=("ORG",)).fit(frame, y)
    pvalues = dict(zip(frame.columns, selector.pvalues_, strict=True))
    assert pvalues["categorical__ORG_a"] == 1.0
    assert pvalues["categorical__ORG_b"] < 0.001
    assert selector.support_[list(frame.columns).index("categorical__ORG_b")]


def test_selector_keeps_frame_column_names() -> None:
    frame, y = _unbalanced_categorical()
    selector = SignificanceSelector(categorical=("ORG",)).fit(frame, y)
    kept = list(selector.get_feature_names_out())
    assert "categorical__ORG_b" in kept
    assert "categorical__ORG_a" not in kept
