"""Power transforms for skewed numeric columns.

`BoxCoxYeoJohnson` picks a transform per column from the rows it is fitted
on: Box-Cox where every training value is strictly positive, Yeo-Johnson
otherwise, and nothing for constant columns or columns holding only 0 and 1
(missing-value indicators). A column whose fitted lambda falls outside
`[-LAMBDA_LIMIT, LAMBDA_LIMIT]` is left untouched too: such lambdas come from
columns dominated by one value and squash them to a handful of levels. Missing
values are ignored in fit and kept in transform. Lambdas are learned at fit
time, so inside a pipeline they come from the training folds only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import PowerTransformer
from sklearn.utils.validation import check_is_fitted

LAMBDA_LIMIT = 5.0


class BoxCoxYeoJohnson(TransformerMixin, BaseEstimator):
    """Box-Cox on strictly positive columns, Yeo-Johnson on the rest.

    Output is not standardised; a scaler follows it in the pipeline.

    Attributes (after `fit`):
        methods_: `"box-cox"`, `"yeo-johnson"` or `"none"` per column.
        lower_: Training minimum per column.
        box_cox_: Transformer for the Box-Cox columns, or `None`.
        yeo_johnson_: Transformer for the Yeo-Johnson columns, or `None`.
    """

    def fit(self, X: object, y: object = None) -> BoxCoxYeoJohnson:
        """Choose a transform per column and learn its lambda.

        Args:
            X: Numeric matrix or frame; NaN is ignored.
            y: Ignored.

        Returns:
            The fitted transformer.
        """
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        values = np.asarray(X, dtype=float)
        self.n_features_in_ = values.shape[1]
        self.lower_ = np.nanmin(values, axis=0)
        self.methods_ = [self._method(values[:, j]) for j in range(values.shape[1])]
        for method in ("box-cox", "yeo-johnson"):
            columns = self._columns(method)
            fitted = self._fit_subset(values, method)
            if fitted is not None:
                for j, lam in zip(columns, fitted.lambdas_, strict=True):
                    if abs(lam) > LAMBDA_LIMIT:
                        self.methods_[j] = "none"
        self.box_cox_ = self._fit_subset(values, "box-cox")
        self.yeo_johnson_ = self._fit_subset(values, "yeo-johnson")
        return self

    def transform(self, X: object) -> np.ndarray:
        """Apply the fitted transforms; column order is kept.

        Args:
            X: Matrix or frame with the fit-time columns.

        Returns:
            A float array of the same shape.
        """
        check_is_fitted(self, "methods_")
        out = np.asarray(X, dtype=float).copy()
        box_cox = self._columns("box-cox")
        if box_cox.size:
            # Box-Cox is undefined at or below 0; validation and test rows can
            # fall below the training minimum.
            clipped = np.maximum(out[:, box_cox], self.lower_[box_cox])
            out[:, box_cox] = self.box_cox_.transform(clipped)
        yeo_johnson = self._columns("yeo-johnson")
        if yeo_johnson.size:
            out[:, yeo_johnson] = self.yeo_johnson_.transform(out[:, yeo_johnson])
        return out

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Return the input names unchanged."""
        check_is_fitted(self, "methods_")
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_.copy()
        return np.asarray([f"x{j}" for j in range(self.n_features_in_)], dtype=object)

    @staticmethod
    def _method(column: np.ndarray) -> str:
        observed = column[~np.isnan(column)]
        # A constant column has no lambda to fit; scipy's Box-Cox raises on it.
        if np.isin(observed, (0.0, 1.0)).all() or np.unique(observed).size < 2:
            return "none"
        return "box-cox" if observed.min() > 0 else "yeo-johnson"

    def _columns(self, method: str) -> np.ndarray:
        return np.flatnonzero([m == method for m in self.methods_])

    def _fit_subset(self, values: np.ndarray, method: str) -> PowerTransformer | None:
        columns = self._columns(method)
        if not columns.size:
            return None
        return PowerTransformer(method=method, standardize=False).fit(
            values[:, columns]
        )
