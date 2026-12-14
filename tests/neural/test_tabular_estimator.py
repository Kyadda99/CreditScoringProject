"""The scikit-learn wrapper around the binary tabular MLP."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from comparison import ComparisonProtocol
from data_loader import DataLoader
from neural.test_tabular_data import tabular_frame
from nn.tabular_estimator import TabularMLPClassifier


@pytest.fixture(scope="module")
def split() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return DataLoader().split(tabular_frame())


def _small(**params: object) -> TabularMLPClassifier:
    return TabularMLPClassifier(hidden_sizes=(8,), epochs=2, device="cpu", **params)


def test_clone_and_set_params() -> None:
    estimator = clone(_small()).set_params(hidden_sizes=(4, 2), learning_rate=0.01)
    assert estimator.get_params()["hidden_sizes"] == (4, 2)
    assert estimator.get_params()["learning_rate"] == 0.01


def test_predict_proba_shape_and_range(split: tuple) -> None:
    X_train, X_test, y_train, _ = split
    estimator = _small().fit(X_train, y_train)
    proba = estimator.predict_proba(X_test)
    assert proba.shape == (len(X_test), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-6)
    assert ((proba >= 0) & (proba <= 1)).all()
    assert set(estimator.predict(X_test)) <= {0, 1}
    assert list(estimator.classes_) == [0, 1]
    assert estimator.n_features_in_ == X_train.shape[1]


def test_same_seed_same_predictions(split: tuple) -> None:
    X_train, X_test, y_train, _ = split
    first = _small().fit(X_train, y_train).predict_proba(X_test)
    second = _small().fit(X_train, y_train).predict_proba(X_test)
    np.testing.assert_allclose(first, second, rtol=1e-5)


def test_works_in_comparison_protocol(split: tuple) -> None:
    X_train, X_test, y_train, y_test = split
    metrics = ComparisonProtocol(cv_splits=2).score(
        Pipeline([("model", _small())]), X_train, y_train, X_test, y_test
    )
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert metrics["n_columns"] == X_train.shape[1]


def test_raw_frame_in_raw_frame_out(split: tuple) -> None:
    X_train, X_test, y_train, _ = split
    assert "CREDIT_INCOME_RATIO" not in X_train.columns
    proba = _small().fit(X_train, y_train).predict_proba(X_test.iloc[:1])
    assert proba.shape == (1, 2)


def test_predict_before_fit_raises(split: tuple) -> None:
    with pytest.raises(Exception, match="fit"):
        _small().predict_proba(split[1])
