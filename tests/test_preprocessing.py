"""Tests for building the preprocessor, without access to real data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer

from config import FeatureGroups
from preprocessing import build_preprocessor


@pytest.fixture
def groups() -> FeatureGroups:
    return FeatureGroups(
        numeric=("AMT_INCOME_TOTAL", "CNT_CHILDREN"),
        categorical=("NAME_CONTRACT_TYPE",),
        binary=("FLAG_MOBIL",),
    )


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "AMT_INCOME_TOTAL": [1000.0, 2000.0, 3000.0, None],
            "CNT_CHILDREN": [0, 1, 2, 3],
            "NAME_CONTRACT_TYPE": ["Cash", "Revolving", "Cash", None],
            "FLAG_MOBIL": [1, 1, 0, 1],
        }
    )


def test_returns_unfitted_column_transformer(groups: FeatureGroups) -> None:
    pre = build_preprocessor(groups)
    assert isinstance(pre, ColumnTransformer)
    # An unfitted transformer has no attributes ending in "_" yet.
    assert not hasattr(pre, "transformers_")


def test_covers_exactly_the_group_columns(groups: FeatureGroups) -> None:
    pre = build_preprocessor(groups)
    covered: list[str] = []
    for _name, _transformer, columns in pre.transformers:
        covered.extend(columns)
    assert sorted(covered) == sorted(groups.all_features)


def test_fits_and_transforms(groups: FeatureGroups, frame: pd.DataFrame) -> None:
    pre = build_preprocessor(groups)
    out = pre.fit_transform(frame)
    assert out.shape[0] == len(frame)
    assert np.isfinite(np.asarray(out, dtype=float)).all(), "imputation left NaN"


def test_unseen_category_does_not_raise(
    groups: FeatureGroups, frame: pd.DataFrame
) -> None:
    """handle_unknown="ignore", or /score would return 500 on a new value."""
    pre = build_preprocessor(groups).fit(frame)
    unseen = pd.DataFrame(
        {
            "AMT_INCOME_TOTAL": [1500.0],
            "CNT_CHILDREN": [1],
            "NAME_CONTRACT_TYPE": ["Unknown type"],
            "FLAG_MOBIL": [1],
        }
    )
    out = pre.transform(unseen)
    assert out.shape[0] == 1


def test_binary_column_is_not_scaled(
    groups: FeatureGroups, frame: pd.DataFrame
) -> None:
    """0/1 flags are not scaled; they must stay themselves."""
    pre = build_preprocessor(groups).fit(frame)
    out = np.asarray(pre.transform(frame), dtype=float)
    binary_column = out[:, -1]
    assert set(np.unique(binary_column)) <= {0.0, 1.0}


# --- The informative-missing branch ---


def test_informative_columns_get_their_own_branch() -> None:
    groups = FeatureGroups(numeric=("a", "b"), categorical=(), binary=())
    preprocessor = build_preprocessor(groups, informative_missing=("a",))
    names = [name for name, _, _ in preprocessor.transformers]
    assert "numeric_informative" in names


def test_informative_branch_receives_only_those_columns() -> None:
    groups = FeatureGroups(numeric=("a", "b"), categorical=(), binary=())
    preprocessor = build_preprocessor(groups, informative_missing=("a",))
    by_name = {name: columns for name, _, columns in preprocessor.transformers}
    assert by_name["numeric_informative"] == ["a"]
    assert by_name["numeric"] == ["b"]


def test_informative_branch_emits_an_indicator_column() -> None:
    """The indicator is an extra column; without it the decision is a claim."""
    groups = FeatureGroups(numeric=("a",), categorical=(), binary=())
    preprocessor = build_preprocessor(groups, informative_missing=("a",))
    frame = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
    assert preprocessor.fit_transform(frame).shape[1] == 2


def test_no_informative_columns_means_no_extra_branch() -> None:
    """A comparison run without indicators must not get an empty transformer."""
    groups = FeatureGroups(numeric=("a",), categorical=(), binary=())
    preprocessor = build_preprocessor(groups, informative_missing=())
    names = [name for name, _, _ in preprocessor.transformers]
    assert "numeric_informative" not in names


def test_informative_columns_absent_from_groups_are_ignored() -> None:
    """A column dropped from the model does not return via INFORMATIVE_MISSING."""
    groups = FeatureGroups(numeric=("a",), categorical=(), binary=())
    preprocessor = build_preprocessor(groups, informative_missing=("zzz",))
    by_name = {name: columns for name, _, columns in preprocessor.transformers}
    assert by_name["numeric"] == ["a"]
    assert "numeric_informative" not in by_name


def _names(preprocessor: ColumnTransformer, frame: pd.DataFrame) -> list[str]:
    return list(preprocessor.fit(frame).get_feature_names_out())


def test_default_imputation_is_unchanged(
    groups: FeatureGroups, frame: pd.DataFrame
) -> None:
    informative = ("AMT_INCOME_TOTAL",)
    default = build_preprocessor(groups, informative_missing=informative)
    median = build_preprocessor(
        groups, informative_missing=informative, imputation="median"
    )
    assert _names(default, frame) == _names(median, frame)
    assert [name for name, _, _ in median.transformers] == [
        "numeric",
        "numeric_informative",
        "categorical",
        "binary",
    ]


def test_mean_imputation_fills_with_training_mean(
    groups: FeatureGroups, frame: pd.DataFrame
) -> None:
    preprocessor = build_preprocessor(
        groups, informative_missing=("AMT_INCOME_TOTAL",), imputation="mean"
    )
    names = _names(preprocessor, frame)
    imputer = preprocessor.named_transformers_["numeric"].named_steps["impute"]
    assert imputer.statistics_[0] == pytest.approx(np.nanmean([1000, 2000, 3000]))
    assert not any("missingindicator" in name for name in names)
    assert "numeric_informative" not in preprocessor.named_transformers_


def test_zero_flag_adds_a_flag_for_every_column_with_missing(
    groups: FeatureGroups, frame: pd.DataFrame
) -> None:
    data = frame.astype({"CNT_CHILDREN": float, "FLAG_MOBIL": float})
    data.loc[1, "CNT_CHILDREN"] = np.nan
    data.loc[2, "FLAG_MOBIL"] = np.nan
    names = _names(build_preprocessor(groups, imputation="zero_flag"), data)
    flags = sorted(name for name in names if "missingindicator_" in name)
    assert len(flags) == 3
    for column in ("AMT_INCOME_TOTAL", "CNT_CHILDREN", "FLAG_MOBIL"):
        assert any(name.endswith(f"missingindicator_{column}") for name in flags)


def test_zero_flag_fills_missing_values_with_zero(
    groups: FeatureGroups, frame: pd.DataFrame
) -> None:
    preprocessor = build_preprocessor(groups, imputation="zero_flag").fit(frame)
    imputer = preprocessor.named_transformers_["numeric"].named_steps["impute"]
    assert imputer.transform(frame[["AMT_INCOME_TOTAL", "CNT_CHILDREN"]])[3, 0] == 0


def test_zero_flag_fills_missing_category_with_its_own_level(
    groups: FeatureGroups, frame: pd.DataFrame
) -> None:
    # read_csv marks a missing string as NaN, not None.
    data = frame.assign(NAME_CONTRACT_TYPE=["Cash", "Revolving", "Cash", np.nan])
    names = _names(build_preprocessor(groups, imputation="zero_flag"), data)
    assert any(name.endswith("NAME_CONTRACT_TYPE_MISSING") for name in names)


def test_zero_flag_tolerates_missing_unseen_in_training(
    groups: FeatureGroups, frame: pd.DataFrame
) -> None:
    preprocessor = build_preprocessor(groups, imputation="zero_flag").fit(frame)
    row = frame.iloc[[0]].astype({"CNT_CHILDREN": float}).copy()
    row.loc[row.index[0], "CNT_CHILDREN"] = np.nan
    width = preprocessor.transform(frame).shape[1]
    assert preprocessor.transform(row).shape[1] == width


def test_unknown_imputation_raises(groups: FeatureGroups) -> None:
    with pytest.raises(ValueError, match="median"):
        build_preprocessor(groups, imputation="knn")


def test_default_rate_encoding_replaces_one_hot(
    groups: FeatureGroups, frame: pd.DataFrame
) -> None:
    preprocessor = build_preprocessor(groups, encoding="default_rate")
    names = list(
        preprocessor.fit(frame, pd.Series([0, 1, 0, 1])).get_feature_names_out()
    )
    assert any(name.endswith("NAME_CONTRACT_TYPE__g0") for name in names)
    assert not any(name.endswith("NAME_CONTRACT_TYPE_Cash") for name in names)


def test_unknown_encoding_raises(groups: FeatureGroups) -> None:
    with pytest.raises(ValueError, match="onehot"):
        build_preprocessor(groups, encoding="woe")


def _numeric_steps(preprocessor: ColumnTransformer) -> dict[str, list[str]]:
    return {
        name: list(pipeline.named_steps)
        for name, pipeline, _ in preprocessor.transformers
        if name.startswith("numeric")
    }


def test_default_transform_is_unchanged(
    groups: FeatureGroups, frame: pd.DataFrame
) -> None:
    informative = ("AMT_INCOME_TOTAL",)
    default = build_preprocessor(groups, informative_missing=informative)
    none = build_preprocessor(groups, informative_missing=informative, transform="none")
    assert all("power" not in steps for steps in _numeric_steps(none).values())
    assert _names(default, frame) == _names(none, frame)


def test_boxcox_adds_power_step_to_numeric_branches(groups: FeatureGroups) -> None:
    preprocessor = build_preprocessor(
        groups, informative_missing=("AMT_INCOME_TOTAL",), transform="boxcox"
    )
    assert _numeric_steps(preprocessor) == {
        "numeric": ["power", "impute", "scale"],
        "numeric_informative": ["power", "impute", "scale"],
    }


def test_boxcox_never_sees_indicator_columns(
    groups: FeatureGroups, frame: pd.DataFrame
) -> None:
    data = frame.astype({"CNT_CHILDREN": float})
    data.loc[1, "CNT_CHILDREN"] = np.nan
    preprocessor = build_preprocessor(
        groups, imputation="zero_flag", transform="boxcox"
    ).fit(data)
    numeric = preprocessor.named_transformers_["numeric"]
    # The power step runs before the imputer adds its indicator columns.
    assert numeric.named_steps["power"].n_features_in_ == 2
    assert numeric.transform(data[["AMT_INCOME_TOTAL", "CNT_CHILDREN"]]).shape[1] == 4


def test_unknown_transform_raises(groups: FeatureGroups) -> None:
    with pytest.raises(ValueError, match="boxcox"):
        build_preprocessor(groups, transform="log")
