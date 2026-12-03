"""Feature transformer tests."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from config import ENGINEERED_FEATURES
from features import FLAG_NOT_EMPLOYED, FeatureEngineer, required_at_fit
from features.ratios import RATIO_FUNCTIONS, RATIO_SOURCES


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "AMT_INCOME_TOTAL": [202500.0, 100000.0],
            "AMT_CREDIT": [406597.5, 200000.0],
            "AMT_ANNUITY": [24700.5, 10000.0],
            "AMT_GOODS_PRICE": [351000.0, 180000.0],
            "CNT_FAM_MEMBERS": [2.0, 1.0],
            "DAYS_BIRTH": [-9461.0, -12000.0],
            "DAYS_EMPLOYED": [-637.0, 365243.0],
            "NAME_CONTRACT_TYPE": ["Cash loans", "Revolving loans"],
        }
    )


def test_registry_matches_the_config_contract() -> None:
    """`RATIO_FUNCTIONS` and `ENGINEERED_FEATURES` must not drift apart."""
    assert set(RATIO_FUNCTIONS) == set(ENGINEERED_FEATURES)


def test_transform_adds_every_engineered_column(frame: pd.DataFrame) -> None:
    result = FeatureEngineer().fit_transform(frame)
    for name in ENGINEERED_FEATURES:
        assert name in result.columns


def test_transform_keeps_the_raw_columns(frame: pd.DataFrame) -> None:
    """Raw columns stay; `ColumnTransformer` decides what is used."""
    result = FeatureEngineer().fit_transform(frame)
    assert "NAME_CONTRACT_TYPE" in result.columns
    assert "AMT_CREDIT" in result.columns


def test_transform_decodes_the_sentinel_in_place(frame: pd.DataFrame) -> None:
    result = FeatureEngineer().fit_transform(frame)
    assert np.isnan(result["DAYS_EMPLOYED"].iloc[1])
    assert result[FLAG_NOT_EMPLOYED].tolist() == [0.0, 1.0]


def test_flag_is_added_even_with_no_engineered_features(frame: pd.DataFrame) -> None:
    """Cleaning on, ratios off."""
    result = FeatureEngineer(features=()).fit_transform(frame)
    assert FLAG_NOT_EMPLOYED in result.columns
    assert "CREDIT_INCOME_RATIO" not in result.columns


def test_input_frame_is_not_mutated(frame: pd.DataFrame) -> None:
    FeatureEngineer().fit_transform(frame)
    assert frame["DAYS_EMPLOYED"].iloc[1] == 365243.0
    assert "CREDIT_INCOME_RATIO" not in frame.columns


def test_transform_is_total_on_a_partial_row(frame: pd.DataFrame) -> None:
    """A /score client sends a subset; a missing column is NaN, not KeyError."""
    engineer = FeatureEngineer().fit(frame)
    partial = pd.DataFrame({"AMT_CREDIT": [1000.0]})
    result = engineer.transform(partial)
    assert np.isnan(result["CREDIT_INCOME_RATIO"].iloc[0])


def test_fit_rejects_a_training_frame_missing_a_source_column(
    frame: pd.DataFrame,
) -> None:
    """At training, a missing source column is a pipeline fault, not a request."""
    with pytest.raises(ValueError, match="AMT_INCOME_TOTAL"):
        FeatureEngineer().fit(frame.drop(columns=["AMT_INCOME_TOTAL"]))


def test_get_feature_names_out_matches_transform(frame: pd.DataFrame) -> None:
    engineer = FeatureEngineer().fit(frame)
    result = engineer.transform(frame)
    assert list(engineer.get_feature_names_out()) == list(result.columns)


def test_transformer_survives_a_joblib_round_trip(
    frame: pd.DataFrame, tmp_path: Path
) -> None:
    """The transformer travels in the artifact, so it must pickle."""
    engineer = FeatureEngineer().fit(frame)
    path = tmp_path / "engineer.joblib"
    joblib.dump(engineer, path)
    restored = joblib.load(path)
    pd.testing.assert_frame_equal(restored.transform(frame), engineer.transform(frame))


def test_clone_preserves_the_features_parameter() -> None:
    """`clone` requires __init__ to store its parameters unchanged."""
    engineer = FeatureEngineer(features=("CREDIT_TERM",))
    assert clone(engineer).features == ("CREDIT_TERM",)


def test_default_features_require_the_same_seven_columns() -> None:
    assert set(required_at_fit(ENGINEERED_FEATURES)) == {
        "AMT_ANNUITY",
        "AMT_CREDIT",
        "AMT_GOODS_PRICE",
        "AMT_INCOME_TOTAL",
        "CNT_FAM_MEMBERS",
        "DAYS_BIRTH",
        "DAYS_EMPLOYED",
    }


def test_fit_accepts_a_frame_without_annuity_when_no_feature_uses_it(
    frame: pd.DataFrame,
) -> None:
    features = tuple(
        f
        for f in ENGINEERED_FEATURES
        if f not in {"ANNUITY_INCOME_RATIO", "CREDIT_TERM"}
    )
    without = frame.drop(columns=["AMT_ANNUITY"])
    result = FeatureEngineer(features=features).fit(without).transform(without)
    assert "ANNUITY_INCOME_RATIO" not in result.columns


def test_fit_still_rejects_missing_annuity_with_default_features(
    frame: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="AMT_ANNUITY"):
        FeatureEngineer().fit(frame.drop(columns=["AMT_ANNUITY"]))


def test_ratio_sources_name_only_known_features() -> None:
    assert set(RATIO_SOURCES) <= set(RATIO_FUNCTIONS)
