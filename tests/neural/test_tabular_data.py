"""Task splits and the encoder feeding the tabular MLP."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config import ID_COLUMN, TARGET
from data_loader import DataLoader
from nn.tabular_data import (
    MULTICLASS_CLASSES,
    MULTICLASS_PROXIES,
    MULTICLASS_TARGET,
    TABULAR_TASKS,
    TabularEncoder,
    make_splits,
)
from regression import REGRESSION_TARGET
from test_characterisation import synthetic_frame

SENTINEL = 365243


def tabular_frame(rows: int = 400, seed: int = 0) -> pd.DataFrame:
    """Raw frame carrying all three targets, NaN categories and the sentinel."""
    frame, target = synthetic_frame(rows=rows, seed=seed)
    rng = np.random.default_rng(seed)
    frame[TARGET] = target
    frame[ID_COLUMN] = np.arange(rows)
    frame[REGRESSION_TARGET] = (
        0.05 * frame["AMT_CREDIT"] * rng.uniform(0.9, 1.1, size=rows)
    )
    income = rng.choice(list(MULTICLASS_CLASSES), size=rows)
    income[:3] = "Student"
    frame[MULTICLASS_TARGET] = income
    frame["ORGANIZATION_TYPE"] = rng.choice(["School", "Medicine", "XNA"], size=rows)
    frame["OCCUPATION_TYPE"] = rng.choice(["Laborers", "Drivers"], size=rows)
    frame.loc[frame.index[::7], ["ORGANIZATION_TYPE", "OCCUPATION_TYPE"]] = np.nan
    frame["DAYS_EMPLOYED"] = -rng.uniform(100, 5000, size=rows)
    frame.loc[frame.index[::5], "DAYS_EMPLOYED"] = SENTINEL
    return frame


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return tabular_frame()


def _names(encoder: TabularEncoder) -> set[str]:
    return set(encoder.numeric_names) | set(encoder.categorical_names)


def test_binary_test_rows_match_the_classical_split(frame: pd.DataFrame) -> None:
    splits = make_splits("binary", frame)
    X_train, X_test, _, _ = DataLoader().split(frame)
    assert splits.X_test.index.equals(X_test.index)
    assert set(splits.X_train.index).isdisjoint(splits.X_val.index)
    assert set(splits.X_train.index) | set(splits.X_val.index) == set(X_train.index)


def test_validation_is_a_stratified_share_of_train(frame: pd.DataFrame) -> None:
    splits = make_splits("binary", frame, val_size=0.2)
    train_rows = len(splits.X_train) + len(splits.X_val)
    assert len(splits.X_val) == pytest.approx(0.2 * train_rows, abs=1)
    assert splits.y_val.mean() == pytest.approx(splits.y_train.mean(), abs=0.05)


def test_multiclass_keeps_four_classes_and_drops_rare_rows(
    frame: pd.DataFrame,
) -> None:
    splits = make_splits("multiclass", frame)
    for y in (splits.y_train, splits.y_val, splits.y_test):
        assert set(y) <= set(MULTICLASS_CLASSES)
    rows = len(splits.y_train) + len(splits.y_val) + len(splits.y_test)
    assert rows == len(frame) - 3


def test_multiclass_inputs_exclude_target_and_proxies(frame: pd.DataFrame) -> None:
    splits = make_splits("multiclass", frame)
    names = _names(TabularEncoder(splits.features, splits.excluded).fit(splits.X_train))
    forbidden = {*MULTICLASS_PROXIES, MULTICLASS_TARGET, TARGET, ID_COLUMN}
    assert names.isdisjoint(forbidden)
    assert not any(name.startswith("EMPLOYED_AGE") for name in names)
    assert MULTICLASS_TARGET not in splits.X_train.columns


def test_binary_inputs_keep_the_employment_columns(frame: pd.DataFrame) -> None:
    splits = make_splits("binary", frame)
    names = _names(TabularEncoder(splits.features, splits.excluded).fit(splits.X_train))
    assert {"DAYS_EMPLOYED", "ORGANIZATION_TYPE", "EMPLOYED_AGE_RATIO"} <= names
    assert TARGET not in names


def test_regression_inputs_exclude_the_annuity(frame: pd.DataFrame) -> None:
    splits = make_splits("regression", frame)
    names = _names(TabularEncoder(splits.features, splits.excluded).fit(splits.X_train))
    assert names.isdisjoint(
        {REGRESSION_TARGET, "ANNUITY_INCOME_RATIO", "CREDIT_TERM", TARGET}
    )
    assert (splits.y_train > 0).all()


def test_unseen_and_missing_categories_get_codes(frame: pd.DataFrame) -> None:
    splits = make_splits("binary", frame)
    encoder = TabularEncoder(splits.features, splits.excluded).fit(splits.X_train)
    column = encoder.categorical_names.index("ORGANIZATION_TYPE")
    rows = splits.X_val.iloc[:2].copy()
    rows["ORGANIZATION_TYPE"] = ["Never seen", np.nan]
    _, codes = encoder.transform(rows)
    assert codes[0, column] == 0
    assert codes[1, column] != 0


def test_encoder_output_is_finite_and_typed(frame: pd.DataFrame) -> None:
    splits = make_splits("binary", frame)
    encoder = TabularEncoder(splits.features, splits.excluded).fit(splits.X_train)
    numeric, codes = encoder.transform(splits.X_test)
    assert numeric.dtype == np.float32
    assert codes.dtype == np.int64
    assert np.isfinite(numeric).all()
    assert numeric.shape == (len(splits.X_test), len(encoder.numeric_names))
    assert codes.shape == (len(splits.X_test), len(encoder.categorical_names))
    assert (codes >= 0).all()
    assert (codes < np.array(encoder.cardinalities)).all()


def test_encoder_learns_from_fit_rows_only(frame: pd.DataFrame) -> None:
    splits = make_splits("binary", frame)
    X_train = splits.X_train.copy()
    X_test = splits.X_test.copy()
    X_test["OCCUPATION_TYPE"] = "Pilots"
    encoder = TabularEncoder(splits.features, splits.excluded).fit(X_train)
    _, codes = encoder.transform(X_test)
    assert (codes[:, encoder.categorical_names.index("OCCUPATION_TYPE")] == 0).all()


def test_transform_before_fit_raises(frame: pd.DataFrame) -> None:
    splits = make_splits("binary", frame)
    with pytest.raises(RuntimeError, match="fit"):
        TabularEncoder(splits.features).transform(splits.X_test)


def test_unknown_task_raises(frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Unknown task"):
        make_splits("ranking", frame)
    assert TABULAR_TASKS == ("binary", "multiclass", "regression")


EMPLOYED_ONLY = {
    "FLAG_WORK_PHONE",
    "REG_CITY_NOT_WORK_CITY",
    "LIVE_CITY_NOT_WORK_CITY",
    "REG_REGION_NOT_WORK_REGION",
    "LIVE_REGION_NOT_WORK_REGION",
    "FLAG_DOCUMENT_6",
}


def test_multiclass_inputs_exclude_employment_only_flags(frame: pd.DataFrame) -> None:
    splits = make_splits("multiclass", frame)
    names = _names(TabularEncoder(splits.features, splits.excluded).fit(splits.X_train))
    assert EMPLOYED_ONLY <= set(splits.X_train.columns)
    assert names.isdisjoint(EMPLOYED_ONLY)


def test_test_size_is_honoured_for_every_task(frame: pd.DataFrame) -> None:
    binary = make_splits("binary", frame, test_size=0.3)
    assert binary.X_test.index.equals(DataLoader(test_size=0.3).split(frame)[1].index)
    for task in ("multiclass", "regression"):
        splits = make_splits(task, frame, test_size=0.3)
        rows = len(splits.X_train) + len(splits.X_val) + len(splits.X_test)
        assert len(splits.X_test) == pytest.approx(0.3 * rows, abs=1)
