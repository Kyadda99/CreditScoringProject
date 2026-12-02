"""Categorical levels grouped by their default rate.

`DefaultRateGrouper` learns, per column, a smoothed default rate for every
level from the rows it is fitted on, cuts the rates into at most `n_groups`
quantile bands and emits one 0/1 indicator per band. Levels seen fewer than
`min_count` times, and levels never seen in training, go to the band that
contains the training default rate, so serving never meets an unknown level.
Inside a pipeline it is refitted on every training fold, which keeps the
target of validation rows out of the grouping.
"""

from __future__ import annotations

from collections.abc import Hashable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class DefaultRateGrouper(TransformerMixin, BaseEstimator):
    """Map each categorical level to a default-rate group, one-hot encoded.

    Attributes (after `fit`, one entry per input column):
        prior_: Default rate of all fit rows.
        edges_: Band edges over the smoothed level rates.
        level_group_: Level (as `str`) to band index, for frequent levels.
        neutral_group_: Band for rare and unseen levels.
        n_bins_: Number of bands.
    """

    def __init__(
        self, n_groups: int = 5, min_count: int = 100, smoothing: float = 20.0
    ) -> None:
        """Store the parameters.

        Args:
            n_groups: Upper bound on the number of bands per column.
            min_count: Rows a level needs to be placed by its own rate.
            smoothing: Weight of the prior in the level rate,
                `(positives + smoothing * prior) / (rows + smoothing)`.
        """
        self.n_groups = n_groups
        self.min_count = min_count
        self.smoothing = smoothing

    def _values(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            return X.to_numpy(dtype=object)
        return np.asarray(X, dtype=object).reshape(len(X), -1)

    def fit(
        self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray | None = None
    ) -> DefaultRateGrouper:
        """Learn the bands from these rows only.

        Args:
            X: Categorical columns.
            y: 0/1 target for the same rows.

        Returns:
            The fitted grouper.

        Raises:
            ValueError: When `y` is missing.
        """
        if y is None:
            raise ValueError(
                "DefaultRateGrouper needs the target to learn default rates"
            )
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        values = self._values(X)
        target = np.asarray(y, dtype=float)
        self.n_features_in_ = values.shape[1]
        self.prior_ = float(target.mean())

        self.edges_: list[np.ndarray] = []
        self.level_group_: list[dict[Hashable, int]] = []
        self.neutral_group_: list[int] = []
        self.n_bins_: list[int] = []
        for column in values.T:
            stats = (
                pd.DataFrame({"level": column.astype(str), "y": target})
                .groupby("level")["y"]
                .agg(["size", "sum"])
            )
            rates = (stats["sum"] + self.smoothing * self.prior_) / (
                stats["size"] + self.smoothing
            )
            eligible = rates[stats["size"] >= self.min_count]
            # More cuts than distinct rates would interpolate edges between
            # neighbouring levels and leave bands no training row falls into.
            bands = min(self.n_groups, eligible.nunique())
            if bands >= 2:
                cuts = np.linspace(0, 1, bands + 1)[1:-1]
                edges = np.unique(np.quantile(eligible.to_numpy(), cuts))
            else:
                edges = np.array([], dtype=float)
            self.edges_.append(edges)
            self.level_group_.append(
                {
                    level: int(np.searchsorted(edges, rate, side="right"))
                    for level, rate in eligible.items()
                }
            )
            self.neutral_group_.append(
                int(np.searchsorted(edges, self.prior_, side="right"))
            )
            self.n_bins_.append(len(edges) + 1)
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return one 0/1 column per band, column by column.

        Args:
            X: Categorical columns in the order seen at fit.

        Returns:
            A float array with exactly one 1 per input column in every row.
        """
        values = self._values(X)
        if values.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} columns, got {values.shape[1]}"
            )
        blocks = []
        for j, column in enumerate(values.T):
            mapping = self.level_group_[j]
            neutral = self.neutral_group_[j]
            index = np.array([mapping.get(str(v), neutral) for v in column], dtype=int)
            blocks.append(np.eye(self.n_bins_[j])[index])
        return np.hstack(blocks)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Return `<column>__g<band>` for every output column.

        Args:
            input_features: Column names; defaults to those seen at fit, else
                `x0`, `x1`, ...

        Returns:
            Output column names.
        """
        if input_features is None:
            input_features = getattr(
                self,
                "feature_names_in_",
                [f"x{j}" for j in range(self.n_features_in_)],
            )
        return np.asarray(
            [
                f"{name}__g{band}"
                for name, bins in zip(input_features, self.n_bins_, strict=True)
                for band in range(bins)
            ],
            dtype=object,
        )
