"""Stratified subsampling of a training set, and a classifier that uses it.

Searches and slow estimators train on part of the 246k-row training split.
The part must keep the 8% default rate, or the model learns a different
problem from the one it is scored on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import train_test_split

from config import RANDOM_STATE

Features = pd.DataFrame | np.ndarray
Labels = pd.Series | np.ndarray


def subsample(
    X: Features, y: Labels, fraction: float, seed: int = RANDOM_STATE
) -> tuple[Features, Labels]:
    """Return a stratified subsample of the training set.

    Stratification is required: at 8% positives a random subsample can shift
    the base rate enough that tuning optimises a different problem from the
    one later trained.

    Args:
        X: Features, a frame or an array.
        y: Labels, a series or an array.
        fraction: Fraction to keep; `>= 1.0` returns everything uncopied.
        seed: Sampling seed.

    Returns:
        `(X_subsample, y_subsample)`.
    """
    if fraction >= 1.0:
        return X, y
    X_sub, _, y_sub, _ = train_test_split(
        X, y, train_size=fraction, stratify=y, random_state=seed
    )
    return X_sub, y_sub


def _take(data: Features | Labels, rows: np.ndarray) -> Features | Labels:
    return data.iloc[rows] if hasattr(data, "iloc") else data[rows]


class SubsampledClassifier(ClassifierMixin, BaseEstimator):
    """Fits a clone of `estimator` on at most `max_rows` stratified rows.

    For estimators whose prediction cost grows with the training set, such as
    kNN, which compares every query with every stored row. Prediction uses
    the fitted clone unchanged.

    Attributes:
        estimator: Unfitted template; never fitted itself.
        max_rows: Most rows the clone is fitted on.
        random_state: Seed of the subsample.
        estimator_: The fitted clone.
        classes_: Class labels seen in `fit`.
        n_features_in_: Input width seen in `fit`.
    """

    def __init__(
        self,
        estimator: BaseEstimator,
        max_rows: int,
        random_state: int = RANDOM_STATE,
    ) -> None:
        """Store the template and the subsample size.

        Args:
            estimator: Classifier to clone and fit.
            max_rows: Most training rows used.
            random_state: Seed of the subsample.
        """
        self.estimator = estimator
        self.max_rows = max_rows
        self.random_state = random_state

    def fit(self, X: Features, y: Labels) -> SubsampledClassifier:
        """Fit the clone on a stratified subsample, or on all rows under the cap.

        Args:
            X: Training features.
            y: Training labels.

        Returns:
            `self`.
        """
        rows = self._rows(np.asarray(y))
        if rows is not None:
            X, y = _take(X, rows), _take(y, rows)
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        self.n_features_in_ = int(np.shape(X)[1])
        return self

    def _rows(self, labels: np.ndarray) -> np.ndarray | None:
        """Positions of the rows to fit on, or `None` for every row.

        A stratified split must hold out at least one row per class, so a set
        just over the cap is used whole. A class the split leaves out (too
        rare for its share of `max_rows`) gets one seeded row back.
        """
        classes = np.unique(labels)
        if len(labels) - self.max_rows < len(classes):
            return None
        positions = np.arange(len(labels))
        rows, _ = train_test_split(
            positions,
            train_size=self.max_rows,
            stratify=labels,
            random_state=self.random_state,
        )
        rng = np.random.default_rng(self.random_state)
        missing = [c for c in classes if c not in set(labels[rows])]
        extra = [rng.choice(positions[labels == c]) for c in missing]
        return np.sort(np.concatenate([rows, np.asarray(extra, dtype=int)]))

    def predict_proba(self, X: Features) -> np.ndarray:
        """Return the fitted clone's class probabilities."""
        return self.estimator_.predict_proba(X)

    def predict(self, X: Features) -> np.ndarray:
        """Return the fitted clone's class predictions."""
        return self.estimator_.predict(X)
