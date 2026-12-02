"""Preprocessor assembly: builds, never fits.

Each feature group gets its own pipeline. The returned `ColumnTransformer` is
unfitted; fitting happens inside a single `Pipeline` with the model so the
imputer cannot be learned on the test set.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import INFORMATIVE_MISSING, FeatureGroups
from grouping import DefaultRateGrouper

IMPUTATIONS: tuple[str, ...] = ("median", "mean", "zero_flag")
"""Missing-value treatments. `median` is the production pipeline: median fill
plus an indicator for the `informative_missing` columns only. `mean` fills
with the mean, no indicators. `zero_flag` fills numbers with 0, adds a 0/1
indicator for every column with missing values, and gives missing categories
their own `MISSING` level."""

ENCODINGS: tuple[str, ...] = ("onehot", "default_rate")
"""Categorical encodings. `default_rate` replaces one-hot levels with
default-rate groups learned from the training rows (`DefaultRateGrouper`)."""


def _numeric_pipeline(strategy: str, *, indicator: bool) -> Pipeline:
    fill = {"fill_value": 0} if strategy == "constant" else {}
    return Pipeline(
        [
            (
                "impute",
                SimpleImputer(strategy=strategy, add_indicator=indicator, **fill),
            ),
            ("scale", StandardScaler()),
        ]
    )


def build_preprocessor(
    groups: FeatureGroups,
    informative_missing: tuple[str, ...] = INFORMATIVE_MISSING,
    *,
    imputation: str = "median",
    encoding: str = "onehot",
) -> ColumnTransformer:
    """Assemble a preprocessor for the given column groups.

    Args:
        groups: Feature groups derived once on the training frame.
        informative_missing: Numeric columns whose missingness carries signal.
            Used by `imputation="median"` only: they get the same pipeline
            plus `add_indicator=True`. Names outside `groups.numeric` are
            ignored, so a dropped column cannot return.
        imputation: One of `IMPUTATIONS`.
        encoding: One of `ENCODINGS`.

    Returns:
        An unfitted `ColumnTransformer`. Columns outside the groups are dropped
        (`remainder="drop"`), keeping the target and id out of the model.

    Raises:
        ValueError: For an unknown `imputation` or `encoding`.
    """
    if imputation not in IMPUTATIONS:
        raise ValueError(
            f"Unknown imputation {imputation!r}; allowed: {', '.join(IMPUTATIONS)}"
        )
    if encoding not in ENCODINGS:
        raise ValueError(
            f"Unknown encoding {encoding!r}; allowed: {', '.join(ENCODINGS)}"
        )

    if imputation == "median":
        informative = [c for c in groups.numeric if c in set(informative_missing)]
    else:
        informative = []
    plain_numeric = [c for c in groups.numeric if c not in set(informative)]

    if imputation == "zero_flag":
        # SimpleImputer keeps an indicator only for columns with missing values
        # at fit time; a column first missing at serving is filled, not flagged.
        numeric = _numeric_pipeline("constant", indicator=True)
        categorical_impute = SimpleImputer(strategy="constant", fill_value="MISSING")
        binary_impute = SimpleImputer(
            strategy="constant", fill_value=0, add_indicator=True
        )
    else:
        numeric = _numeric_pipeline(imputation, indicator=False)
        categorical_impute = SimpleImputer(strategy="most_frequent")
        binary_impute = SimpleImputer(strategy="most_frequent")

    # Same imputation plus a 0/1 column marking where the value was missing.
    # The indicator goes through the same StandardScaler as the value.
    numeric_informative = _numeric_pipeline("median", indicator=True)
    if encoding == "default_rate":
        categorical = Pipeline(
            [("impute", categorical_impute), ("group", DefaultRateGrouper())]
        )
    else:
        categorical = Pipeline(
            [
                ("impute", categorical_impute),
                # handle_unknown="ignore": production will see categories
                # absent from training; without this the encoder raises and
                # /score returns 500.
                (
                    "encode",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
    # 0/1 flags need imputation only; scaling would obscure regression
    # coefficients without adding anything.
    binary = Pipeline([("impute", binary_impute)])

    transformers: list[tuple[str, Pipeline, list[str]]] = [
        ("numeric", numeric, plain_numeric),
        ("categorical", categorical, list(groups.categorical)),
        ("binary", binary, list(groups.binary)),
    ]
    # Added conditionally: ColumnTransformer with an empty column list is
    # unreliable in get_feature_names_out.
    if informative:
        transformers.insert(
            1, ("numeric_informative", numeric_informative, informative)
        )

    return ColumnTransformer(transformers, remainder="drop")
