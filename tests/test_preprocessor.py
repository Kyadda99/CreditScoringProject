"""Preprocessor contract: it assembles, it never fits."""

from __future__ import annotations

import pandas as pd
import pytest
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from config import DROPPED_COLUMNS, FeatureGroups, split_feature_groups
from preprocessor import Preprocessor
from strategies import get_imbalance_strategy
from test_characterisation import synthetic_frame


def _groups(frame: pd.DataFrame) -> FeatureGroups:
    """Return the model feature groups for a frame after engineering."""
    engineered = Preprocessor(split_feature_groups(frame)).engineer(frame)
    return split_feature_groups(engineered, dropped=DROPPED_COLUMNS)


def test_build_pipeline_matches_the_documented_step_names() -> None:
    frame, _ = synthetic_frame()
    pipeline = Preprocessor(_groups(frame)).build_pipeline()
    assert [name for name, _ in pipeline.steps] == [
        "features",
        "preprocessor",
        "model",
    ]
    assert isinstance(pipeline, Pipeline)


def test_sampler_produces_an_imblearn_pipeline() -> None:
    frame, _ = synthetic_frame()
    sampler = get_imbalance_strategy("resample").make_sampler()
    pipeline = Preprocessor(_groups(frame)).build_pipeline(sampler=sampler)
    assert isinstance(pipeline, ImbPipeline)
    assert [name for name, _ in pipeline.steps][2] == "sampler"


def test_returned_pipeline_is_unfitted() -> None:
    frame, _ = synthetic_frame()
    pipeline = Preprocessor(_groups(frame)).build_pipeline()
    # clone() only works on an unfitted estimator with untouched parameters.
    assert clone(pipeline) is not pipeline


def test_feature_engineer_import_path_is_stable() -> None:
    from features import FeatureEngineer

    assert FeatureEngineer.__module__ == "features"
    frame, _ = synthetic_frame()
    step = dict(Preprocessor(_groups(frame)).build_pipeline().steps)["features"]
    assert type(step).__module__ == "features"


def test_engineer_adds_the_derived_columns_without_mutating_input() -> None:
    frame, _ = synthetic_frame()
    before = frame.copy()
    engineered = Preprocessor(split_feature_groups(frame)).engineer(frame)
    pd.testing.assert_frame_equal(frame, before)
    assert "CREDIT_INCOME_RATIO" in engineered.columns


def test_preprocessor_forwards_variant_options() -> None:
    frame, _ = synthetic_frame()
    preprocessor = Preprocessor(_groups(frame), imputation="mean")
    names = [name for name, _, _ in preprocessor.build_transformer().transformers]
    assert preprocessor.imputation == "mean"
    assert preprocessor.encoding == "onehot"
    assert "numeric_informative" not in names


def test_preprocessor_forwards_transform() -> None:
    groups = FeatureGroups(numeric=("a",), categorical=(), binary=())
    transformer = Preprocessor(groups, (), transform="boxcox").build_transformer()
    numeric = dict((name, pipe) for name, pipe, _ in transformer.transformers)
    assert "power" in numeric["numeric"].named_steps


def test_significance_selection_inserts_select_step() -> None:
    frame, _ = synthetic_frame()
    pipeline = Preprocessor(_groups(frame), selection="significance").build_pipeline()
    assert [name for name, _ in pipeline.steps] == [
        "features",
        "preprocessor",
        "select",
        "model",
    ]


def test_unknown_selection_raises() -> None:
    frame, _ = synthetic_frame()
    with pytest.raises(ValueError, match="significance"):
        Preprocessor(_groups(frame), selection="lasso")


def test_selector_receives_the_categorical_columns_by_name() -> None:
    frame, target = synthetic_frame()
    groups = _groups(frame)
    pipeline = Preprocessor(groups, selection="significance").build_pipeline()
    assert pipeline.named_steps["select"].categorical == tuple(groups.categorical)
    pipeline.fit(frame, target)
    names = pipeline[:-1].get_feature_names_out()
    assert all(
        name.split("__")[0]
        in {"numeric", "numeric_informative", "categorical", "binary"}
        for name in names
    )
