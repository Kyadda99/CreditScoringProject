"""The binary tabular MLP as a scikit-learn classifier.

`fit` takes raw application columns and the default label, holds out a
stratified share of them for early stopping and trains through
`fit_tabular`, the same code path as `cs-train-mlp`. That lets the MLP be
scored by the comparison protocol next to the classical models.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted

from config import ENGINEERED_FEATURES, RANDOM_STATE
from nn.tabular_data import VAL_SIZE
from nn.tabular_training import (
    BATCH_SIZE,
    DROPOUT,
    HIDDEN_SIZES,
    LEARNING_RATE,
    MAX_EPOCHS,
    fit_tabular,
)


class TabularMLPClassifier(ClassifierMixin, BaseEstimator):
    """Binary MLP with categorical embeddings behind `fit` / `predict_proba`.

    Attributes:
        fitted_: The trained network with its encoder and codec.
        classes_: `[0, 1]`.
        n_features_in_: Number of raw columns seen at fit.
    """

    def __init__(
        self,
        hidden_sizes: Sequence[int] = HIDDEN_SIZES,
        dropout: float = DROPOUT,
        epochs: int = MAX_EPOCHS,
        batch_size: int = BATCH_SIZE,
        learning_rate: float = LEARNING_RATE,
        val_size: float = VAL_SIZE,
        random_state: int = RANDOM_STATE,
        device: str | None = None,
    ) -> None:
        """Store the hyperparameters; fit nothing."""
        self.hidden_sizes = hidden_sizes
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.val_size = val_size
        self.random_state = random_state
        self.device = device

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> TabularMLPClassifier:
        """Train on `X`, stopping on the loss of a stratified hold-out."""
        y = pd.Series(np.asarray(y), index=X.index)
        X_train, X_val, y_train, y_val = train_test_split(
            X,
            y,
            test_size=self.val_size,
            stratify=y,
            random_state=self.random_state,
        )
        self.fitted_ = fit_tabular(
            "binary",
            X_train,
            y_train,
            X_val,
            y_val,
            features=ENGINEERED_FEATURES,
            hidden_sizes=self.hidden_sizes,
            dropout=self.dropout,
            epochs=self.epochs,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            device=torch.device(self.device) if self.device else None,
            seed=self.random_state,
        )
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return `[N, 2]` probabilities of no default and default."""
        check_is_fitted(self, "fitted_")
        positive = self.fitted_.codec.decode(self.fitted_.outputs(X))
        return np.column_stack([1.0 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return 0/1 at probability 0.5; the comparison sets its own threshold."""
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
