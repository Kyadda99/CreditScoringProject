"""Splits and input encoding for the tabular MLP on the Home Credit data.

Three tasks share one network: default (`TARGET`, binary), income type
(`NAME_INCOME_TYPE`, multiclass) and the loan annuity (`AMT_ANNUITY`,
regression). Each task gets its own train / validation / test rows and its
own input columns; the encoder turns numbers into a scaled matrix and
categories into integer codes for embedding layers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from config import (
    DROPPED_COLUMNS,
    ENGINEERED_FEATURES,
    ID_COLUMN,
    RANDOM_STATE,
    TARGET,
    FeatureGroups,
    split_feature_groups,
)
from data_loader import TEST_SIZE, DataLoader
from features import FeatureEngineer
from features.ratios import RATIO_SOURCES
from preprocessing import build_preprocessor
from regression import REGRESSION_FEATURES, regression_split

TABULAR_TASKS: tuple[str, ...] = ("binary", "multiclass", "regression")

MULTICLASS_TARGET = "NAME_INCOME_TYPE"

MULTICLASS_CLASSES: tuple[str, ...] = (
    "Commercial associate",
    "Pensioner",
    "State servant",
    "Working",
)
"""The four income types with more than 20,000 rows each; the other four have
5 to 22 rows together and are dropped."""

MULTICLASS_PROXIES: tuple[str, ...] = (
    "DAYS_EMPLOYED",
    "FLAG_NOT_EMPLOYED",
    "EMPLOYED_AGE_RATIO",
    "ORGANIZATION_TYPE",
    "OCCUPATION_TYPE",
    "FLAG_WORK_PHONE",
    "REG_CITY_NOT_WORK_CITY",
    "LIVE_CITY_NOT_WORK_CITY",
    "REG_REGION_NOT_WORK_REGION",
    "LIVE_REGION_NOT_WORK_REGION",
    "FLAG_DOCUMENT_6",
)
"""Inputs that give Pensioner away. The employment sentinel and its derived
columns, `ORGANIZATION_TYPE == "XNA"` and a missing `OCCUPATION_TYPE` each mark
over 99.9% of pensioners; the five work-address and work-phone flags are 1 for
0.02% of pensioners and 47% of the others; 92% of the rows with
`FLAG_DOCUMENT_6` are pensioners."""

MULTICLASS_FEATURES: tuple[str, ...] = tuple(
    name
    for name in ENGINEERED_FEATURES
    if "DAYS_EMPLOYED" not in RATIO_SOURCES.get(name, ())
)

VAL_SIZE = 0.15
"""Share of the training rows held out for early stopping."""

MISSING_LEVEL = "MISSING"


@dataclass(frozen=True)
class TabularSplits:
    """Rows and input contract of one task.

    Attributes:
        task: One of `TABULAR_TASKS`.
        features: Derived features computed by `FeatureEngineer`.
        excluded: Columns kept out of the inputs on top of `DROPPED_COLUMNS`.
    """

    task: str
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    features: tuple[str, ...]
    excluded: tuple[str, ...]


def _hold_out(
    X: pd.DataFrame, y: pd.Series, size: float, stratify: bool
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(
        X,
        y,
        test_size=size,
        stratify=y if stratify else None,
        random_state=RANDOM_STATE,
    )


def make_splits(
    task: str,
    df: pd.DataFrame,
    val_size: float = VAL_SIZE,
    test_size: float = TEST_SIZE,
) -> TabularSplits:
    """Split the raw frame for one task.

    The binary test rows are those of `DataLoader.split`, so the MLP is
    scored on the same rows as the classical models. The regression rows are
    those of `regression_split`.

    Args:
        task: One of `TABULAR_TASKS`.
        df: Raw frame from `data.load_data`.
        val_size: Share of the training rows used for validation.
        test_size: Test share, as `TrainingSettings.test_size` for the
            classical models.

    Returns:
        Train, validation and test rows with the task's input contract.

    Raises:
        ValueError: For an unknown task.
    """
    if task == "binary":
        X_train, X_test, y_train, y_test = DataLoader(test_size=test_size).split(df)
        features, excluded, stratify = ENGINEERED_FEATURES, (), True
    elif task == "regression":
        X_train, X_test, y_train, y_test = regression_split(df, test_size=test_size)
        features, excluded, stratify = REGRESSION_FEATURES, (), False
    elif task == "multiclass":
        frame = df[df[MULTICLASS_TARGET].isin(MULTICLASS_CLASSES)]
        y = frame[MULTICLASS_TARGET]
        X = frame.drop(columns=[MULTICLASS_TARGET, TARGET, ID_COLUMN], errors="ignore")
        X_train, X_test, y_train, y_test = _hold_out(X, y, test_size, stratify=True)
        features, excluded, stratify = MULTICLASS_FEATURES, MULTICLASS_PROXIES, True
    else:
        raise ValueError(f"Unknown task {task!r}; allowed: {', '.join(TABULAR_TASKS)}")
    X_train, X_val, y_train, y_val = _hold_out(X_train, y_train, val_size, stratify)
    return TabularSplits(
        task=task,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        features=features,
        excluded=excluded,
    )


class TabularEncoder:
    """Raw columns to `(numeric float32 matrix, int64 category codes)`.

    Numbers and 0/1 flags go through the production preprocessor with the
    Box-Cox / Yeo-Johnson transform: median imputation, missing indicators
    and scaling. Missing categories become their own level; code 0 is
    reserved for a level not seen at fit, so every known level starts at 1.

    Attributes:
        numeric_names: Columns behind the numeric matrix, before indicators.
        categorical_names: One column per code column, in order.
        cardinalities: Number of codes per categorical column, including 0.
    """

    def __init__(
        self, features: tuple[str, ...], excluded: tuple[str, ...] = ()
    ) -> None:
        """Store the input contract; fit nothing.

        Args:
            features: Derived features to compute.
            excluded: Columns removed from the inputs on top of
                `DROPPED_COLUMNS`.
        """
        self.features = features
        self.excluded = excluded
        self.numeric_names: tuple[str, ...] = ()
        self.categorical_names: tuple[str, ...] = ()
        self.cardinalities: tuple[int, ...] = ()
        self._engineer = FeatureEngineer(features=features)
        self._numeric: ColumnTransformer | None = None
        self._categorical: Pipeline | None = None

    def fit(self, X: pd.DataFrame) -> TabularEncoder:
        """Learn imputation, transforms, scaling and levels from `X` only."""
        engineered = self._engineer.fit_transform(X)
        groups = split_feature_groups(
            engineered, dropped=DROPPED_COLUMNS + self.excluded
        )
        self.numeric_names = groups.numeric + groups.binary
        self.categorical_names = groups.categorical
        self._numeric = build_preprocessor(
            FeatureGroups(groups.numeric, (), groups.binary), transform="boxcox"
        ).fit(engineered)
        self._categorical = Pipeline(
            [
                (
                    "impute",
                    SimpleImputer(strategy="constant", fill_value=MISSING_LEVEL),
                ),
                (
                    "encode",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value", unknown_value=-1
                    ),
                ),
            ]
        )
        if self.categorical_names:
            self._categorical.fit(engineered[list(self.categorical_names)])
            levels = self._categorical.named_steps["encode"].categories_
            self.cardinalities = tuple(len(level) + 1 for level in levels)
        return self

    def transform(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return `(numeric [N, F] float32, codes [N, C] int64)`.

        Raises:
            RuntimeError: When called before `fit`.
        """
        if self._numeric is None or self._categorical is None:
            raise RuntimeError("TabularEncoder must be fit before transform")
        engineered = self._engineer.transform(X)
        numeric = np.asarray(self._numeric.transform(engineered), dtype=np.float32)
        if not self.categorical_names:
            return numeric, np.zeros((len(X), 0), dtype=np.int64)
        codes = self._categorical.transform(engineered[list(self.categorical_names)])
        return numeric, (np.asarray(codes) + 1).astype(np.int64)
