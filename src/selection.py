"""Feature selection by statistical significance.

`SignificanceSelector` fits an unweighted logistic model with statsmodels on
the rows it is fitted on and keeps the columns whose Wald p-value is at most
`alpha`. Constant columns, and columns that are an exact linear combination of
others (one level of every one-hot group, for example), cannot be estimated;
they get p = 1 and the model is fitted on the remaining columns. Inside a
pipeline it sits after the preprocessor, so it is refitted on every training
fold and validation rows never influence which columns stay. For each
categorical column named in `categorical`, the most frequent level is the
reference: it gets p = 1 and every other level is tested against it.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
import scipy.linalg
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin
from sklearn.utils.validation import check_is_fitted

logger = logging.getLogger(__name__)

MAX_ITER = 2000
"""Iteration cap of the BFGS fit."""


def reference_levels(
    names: list[str], values: np.ndarray, categorical: tuple[str, ...]
) -> list[int]:
    """Return the index of the most frequent level of each one-hot group.

    A level column is named `categorical__<column>_<level>`; a name matching
    several categorical columns belongs to the longest one.

    Args:
        names: Input column names.
        values: Input matrix.
        categorical: Categorical source column names.

    Returns:
        One column index per group that has at least two levels.
    """
    groups: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        owners = [c for c in categorical if name.startswith(f"categorical__{c}_")]
        if owners:
            groups.setdefault(max(owners, key=len), []).append(index)
    return [
        max(members, key=lambda j: values[:, j].sum())
        for members in groups.values()
        if len(members) > 1
    ]


def estimable_columns(values: np.ndarray) -> np.ndarray:
    """Return the columns a model with an intercept can estimate.

    Columns are centred before a pivoted QR, so a set of columns summing to a
    constant loses one of its own members rather than the intercept.

    Args:
        values: Matrix without a constant column added.

    Returns:
        Sorted indices of non-constant columns forming a full-rank set with
        the intercept.
    """
    varying = np.flatnonzero(np.ptp(values, axis=0) > 0)
    if not varying.size:
        return varying
    centred = values[:, varying] - values[:, varying].mean(axis=0)
    _, r, pivots = scipy.linalg.qr(centred, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(r))
    tolerance = diagonal[0] * max(centred.shape) * np.finfo(float).eps * 1e3
    rank = int((diagonal > tolerance).sum())
    return np.sort(varying[pivots[:rank]])


class SignificanceSelector(SelectorMixin, BaseEstimator):
    """Keep the columns with a Wald p-value at or below `alpha`.

    Attributes (after `fit`):
        pvalues_: One p-value per input column, intercept excluded; a column
            that is a linear combination of others, or that the fit could not
            estimate, gets 1.0.
        support_: Kept columns. Never empty: if no column passes, the one
            with the smallest p-value is kept.
    """

    def __init__(self, alpha: float = 0.05, categorical: tuple[str, ...] = ()) -> None:
        """Store the parameters.

        Args:
            alpha: Largest p-value a column may have and still be kept.
            categorical: Categorical source columns; their levels are found by
                name, so `fit` needs a frame with the preprocessor's names.
        """
        self.alpha = alpha
        self.categorical = categorical

    def fit(self, X: object, y: object = None) -> SignificanceSelector:
        """Fit the logistic model and choose the columns.

        Args:
            X: Numeric matrix or frame, no missing values.
            y: 0/1 labels.

        Returns:
            The fitted selector.

        Raises:
            ValueError: If `y` is missing.
        """
        if y is None:
            raise ValueError(
                "SignificanceSelector needs the target to compute p-values; "
                "call fit(X, y)."
            )
        # statsmodels is installed with the training dependencies only.
        import statsmodels.api as sm

        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        values = np.asarray(X, dtype=float)
        self.n_features_in_ = values.shape[1]
        names = [str(n) for n in getattr(self, "feature_names_in_", [])]
        references = reference_levels(names, values, self.categorical)
        candidates = np.setdiff1d(np.arange(values.shape[1]), references)
        kept = candidates[estimable_columns(values[:, candidates])]
        design = sm.add_constant(values[:, kept], has_constant="add")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = sm.Logit(np.asarray(y, dtype=float), design).fit(
                method="bfgs", maxiter=MAX_ITER, disp=0
            )
        if caught:
            logger.warning(
                "statsmodels warned while fitting %d columns: %s",
                values.shape[1],
                caught[0].message,
            )
        pvalues = np.ones(values.shape[1])
        pvalues[kept] = np.asarray(result.pvalues, dtype=float)[1:]
        self.pvalues_ = np.where(np.isfinite(pvalues), pvalues, 1.0)
        support = self.pvalues_ <= self.alpha
        if not support.any():
            support[np.argmin(self.pvalues_)] = True
        self.support_ = support
        return self

    def _get_support_mask(self) -> np.ndarray:
        check_is_fitted(self, "support_")
        return self.support_
