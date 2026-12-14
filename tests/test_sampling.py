"""Stratified subsampling and the subsampled classifier."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.neighbors import KNeighborsClassifier

from sampling import SubsampledClassifier, subsample


def _data(n: int, rate: float = 0.10) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    y = pd.Series(rng.binomial(1, rate, n), name="TARGET")
    X = pd.DataFrame(
        {"a": rng.normal(size=n) + y * 1.5, "b": rng.normal(size=n)},
    )
    return X, y


def _knn(max_rows: int, seed: int = 42) -> SubsampledClassifier:
    return SubsampledClassifier(
        KNeighborsClassifier(n_neighbors=5), max_rows=max_rows, random_state=seed
    )


def test_subsample_keeps_the_class_ratio() -> None:
    """The subsample must be stratified, or tuning sees a different problem.

    At 8% positives a random subsample can shift the base rate enough that the
    optimisation targets a different distribution from the one later trained.
    """
    frame, target = _data(1000, rate=0.25)
    X, y = subsample(frame, target, fraction=0.25, seed=42)
    assert len(X) == len(y) == 250
    assert abs(y.mean() - target.mean()) < 0.02


def test_subsample_returns_everything_when_fraction_is_one() -> None:
    frame, target = _data(100)
    X, y = subsample(frame, target, fraction=1.0, seed=42)
    assert len(X) == 100
    assert X is frame


def test_subsampled_classifier_fits_on_a_stratified_subsample() -> None:
    X, y = _data(2000)
    clf = _knn(max_rows=500).fit(X, y)
    assert clf.estimator_.n_samples_fit_ == 500
    fitted_labels = clf.estimator_._y
    assert abs(fitted_labels.mean() - y.mean()) < 0.01


def test_subsampled_classifier_uses_every_row_under_the_cap() -> None:
    X, y = _data(300)
    clf = _knn(max_rows=500).fit(X, y)
    assert clf.estimator_.n_samples_fit_ == 300


def test_subsampled_classifier_accepts_arrays() -> None:
    """Inside a pipeline the model step receives arrays, not frames."""
    X, y = _data(2000)
    clf = _knn(max_rows=500).fit(X.to_numpy(), y.to_numpy())
    assert clf.estimator_.n_samples_fit_ == 500
    assert clf.predict_proba(X.to_numpy()).shape == (2000, 2)


def test_subsampled_classifier_is_seeded() -> None:
    X, y = _data(2000)
    first = _knn(max_rows=300, seed=42).fit(X, y).predict_proba(X)
    again = _knn(max_rows=300, seed=42).fit(X, y).predict_proba(X)
    other = _knn(max_rows=300, seed=7).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def test_subsampled_classifier_clones_and_sets_nested_params() -> None:
    X, y = _data(400)
    clf = clone(_knn(max_rows=200)).set_params(estimator__n_neighbors=7)
    assert clf.get_params()["estimator__n_neighbors"] == 7
    clf.fit(X, y)
    assert clf.estimator_.n_neighbors == 7
    np.testing.assert_array_equal(clf.classes_, [0, 1])
    assert clf.n_features_in_ == 2
    np.testing.assert_array_equal(
        clf.predict(X), clf.classes_[clf.predict_proba(X).argmax(axis=1)]
    )


def test_subsampled_classifier_does_not_fit_the_template() -> None:
    """`clone` semantics: the estimator passed in stays unfitted."""
    X, y = _data(400)
    template = KNeighborsClassifier(n_neighbors=5)
    SubsampledClassifier(template, max_rows=200).fit(X, y)
    assert not hasattr(template, "n_samples_fit_")


def test_subsampled_classifier_fits_one_row_over_the_cap() -> None:
    """A stratified split cannot hold out a single row; keep every row."""
    X, y = _data(501)
    clf = _knn(max_rows=500).fit(X, y)
    assert clf.estimator_.n_samples_fit_ in (500, 501)
    assert clf.predict_proba(X).shape == (501, 2)


def test_subsampled_classifier_keeps_a_rare_class() -> None:
    """Both classes must survive the subsample, or predict_proba loses a column."""
    X, y = _data(1000, rate=0.0)
    y.iloc[:3] = 1
    clf = _knn(max_rows=10).fit(X, y)
    np.testing.assert_array_equal(clf.classes_, [0, 1])
    assert set(clf.estimator_._y) == {0, 1}
    assert clf.predict_proba(X).shape == (1000, 2)


def test_subsampled_classifier_draws_exactly_max_rows() -> None:
    X, y = _data(50_001 + 999)
    clf = SubsampledClassifier(
        KNeighborsClassifier(n_neighbors=5), max_rows=50_000
    ).fit(X, y)
    assert clf.estimator_.n_samples_fit_ == 50_000
