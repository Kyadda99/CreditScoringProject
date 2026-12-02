"""BoxCoxYeoJohnson: power transform chosen per column, learned on fit rows."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import skew

from transforms import BoxCoxYeoJohnson

RNG = np.random.default_rng(42)


def test_positive_column_gets_box_cox_others_yeo_johnson() -> None:
    zero = RNG.exponential(size=500)
    zero[0] = 0.0
    frame = pd.DataFrame(
        {
            "pos": RNG.lognormal(size=500) + 0.1,
            "neg": RNG.normal(size=500),
            "zero": zero,
        }
    )
    transformer = BoxCoxYeoJohnson().fit(frame)
    assert transformer.methods_ == ["box-cox", "yeo-johnson", "yeo-johnson"]


def test_transform_reduces_skew() -> None:
    x = np.random.default_rng(42).lognormal(size=2000).reshape(-1, 1)
    out = BoxCoxYeoJohnson().fit_transform(x)
    assert abs(skew(out[:, 0])) < 0.2 * abs(skew(x[:, 0]))


def test_zero_one_columns_pass_through() -> None:
    flags = (RNG.random(300) > 0.7).astype(float)
    X = np.column_stack([RNG.lognormal(size=300), flags])
    transformer = BoxCoxYeoJohnson().fit(X)
    out = transformer.transform(X)
    assert transformer.methods_[1] == "none"
    assert np.array_equal(out[:, 1], flags)


def test_box_cox_column_clips_non_positive_values_at_transform() -> None:
    x = (RNG.lognormal(size=400) + 0.5).reshape(-1, 1)
    transformer = BoxCoxYeoJohnson().fit(x)
    lower = transformer.lower_[0]
    out = transformer.transform(np.array([[0.0], [-5.0], [lower]]))
    assert np.isfinite(out).all()
    assert out[0, 0] == out[1, 0] == out[2, 0]


def test_output_is_finite_for_large_values() -> None:
    x = (RNG.lognormal(size=1000) * 1e5).reshape(-1, 1)
    x[0, 0] = 1e8
    X = np.column_stack([x[:, 0], x[:, 0] - 5e4])
    assert np.isfinite(BoxCoxYeoJohnson().fit_transform(X)).all()


def test_constant_column_does_not_raise() -> None:
    X = np.column_stack([np.full(100, 3.0), RNG.normal(size=100)])
    assert np.isfinite(BoxCoxYeoJohnson().fit_transform(X)).all()


def test_learns_only_from_fit_rows() -> None:
    x = np.random.default_rng(7).lognormal(sigma=1.5, size=500)
    x[250:] = np.sqrt(x[250:])
    x = x.reshape(-1, 1)
    first = BoxCoxYeoJohnson().fit(x[:250]).box_cox_.lambdas_[0]
    everything = BoxCoxYeoJohnson().fit(x).box_cox_.lambdas_[0]
    again = BoxCoxYeoJohnson().fit(x[:250]).box_cox_.lambdas_[0]
    assert first != everything
    assert first == again


def test_feature_names_pass_through() -> None:
    frame = pd.DataFrame({"a": RNG.lognormal(size=50), "b": RNG.normal(size=50)})
    names = BoxCoxYeoJohnson().fit(frame).get_feature_names_out()
    assert list(names) == ["a", "b"]


def test_extreme_lambda_means_no_transform() -> None:
    spike = np.zeros(2000)
    spike[:20] = np.arange(1, 21) % 5 + 1
    X = np.column_stack([spike, RNG.lognormal(size=2000)])
    transformer = BoxCoxYeoJohnson().fit(X)
    assert transformer.methods_ == ["none", "box-cox"]
    assert np.array_equal(transformer.transform(X)[:, 0], spike)


def test_missing_values_are_ignored_in_fit_and_kept() -> None:
    x = np.random.default_rng(4).lognormal(size=600)
    with_nan = x.copy()
    with_nan[::3] = np.nan
    fitted = BoxCoxYeoJohnson().fit(with_nan.reshape(-1, 1))
    observed = BoxCoxYeoJohnson().fit(x[~np.isnan(with_nan)].reshape(-1, 1))
    assert fitted.box_cox_.lambdas_[0] == pytest.approx(observed.box_cox_.lambdas_[0])
    out = fitted.transform(with_nan.reshape(-1, 1))
    assert np.isnan(out[::3, 0]).all()
