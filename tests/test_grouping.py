"""DefaultRateGrouper: categories grouped by default rate, learned on fit rows."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from grouping import DefaultRateGrouper


def _frame(levels: dict[str, tuple[int, float]], seed: int = 0) -> tuple:
    """Build one categorical column where each level has a fixed default rate.

    Args:
        levels: `{level: (rows, default rate)}`.
        seed: Shuffle seed.

    Returns:
        `(frame with column "ORG", labels)`.
    """
    values: list[str] = []
    target: list[int] = []
    for level, (rows, rate) in levels.items():
        positives = int(round(rows * rate))
        values += [level] * rows
        target += [1] * positives + [0] * (rows - positives)
    order = np.random.default_rng(seed).permutation(len(values))
    frame = pd.DataFrame({"ORG": np.array(values, dtype=object)[order]})
    return frame, pd.Series(np.array(target)[order])


@pytest.fixture
def two_bands() -> tuple:
    return _frame(
        {"a": (200, 0.05), "b": (200, 0.06), "c": (200, 0.5), "d": (200, 0.55)}
    )


def test_levels_with_similar_default_rate_share_a_group(two_bands: tuple) -> None:
    frame, y = two_bands
    grouper = DefaultRateGrouper(n_groups=2, min_count=10, smoothing=0).fit(frame, y)
    groups = grouper.level_group_[0]
    assert groups["a"] == groups["b"]
    assert groups["c"] == groups["d"]
    assert groups["a"] != groups["c"]


def test_transform_emits_one_hot_groups(two_bands: tuple) -> None:
    frame, y = two_bands
    grouper = DefaultRateGrouper(n_groups=2, min_count=10, smoothing=0).fit(frame, y)
    out = grouper.transform(frame)
    assert out.shape == (len(frame), sum(grouper.n_bins_))
    assert np.allclose(out.sum(axis=1), 1.0)


def test_unseen_level_maps_to_neutral_group(two_bands: tuple) -> None:
    frame, y = two_bands
    grouper = DefaultRateGrouper(n_groups=2, min_count=10, smoothing=0).fit(frame, y)
    out = grouper.transform(pd.DataFrame({"ORG": ["zzz"]}))
    assert out.sum() == 1.0
    assert out[0, grouper.neutral_group_[0]] == 1.0


def test_rare_level_maps_to_neutral_group() -> None:
    frame, y = _frame({"a": (200, 0.0), "b": (200, 0.9), "rare": (5, 1.0)})
    grouper = DefaultRateGrouper(n_groups=2, min_count=50, smoothing=0).fit(frame, y)
    rare = grouper.transform(pd.DataFrame({"ORG": ["rare"]}))
    unseen = grouper.transform(pd.DataFrame({"ORG": ["zzz"]}))
    assert np.array_equal(rare, unseen)


def test_all_rare_levels_give_one_group(two_bands: tuple) -> None:
    frame, y = two_bands
    grouper = DefaultRateGrouper(min_count=10_000).fit(frame, y)
    assert grouper.n_bins_ == [1]
    assert np.array_equal(grouper.transform(frame), np.ones((len(frame), 1)))


def test_grouper_learns_only_from_fit_rows() -> None:
    low, y_low = _frame({"a": (200, 0.0), "b": (200, 0.5)}, seed=1)
    high, y_high = _frame({"a": (200, 1.0), "b": (200, 0.5)}, seed=2)
    params = {"n_groups": 2, "min_count": 10, "smoothing": 0}

    on_low = DefaultRateGrouper(**params).fit(low, y_low)
    on_low.transform(high)
    alone = DefaultRateGrouper(**params).fit(low, y_low)
    on_all = DefaultRateGrouper(**params).fit(
        pd.concat([low, high], ignore_index=True),
        pd.concat([y_low, y_high], ignore_index=True),
    )

    assert on_low.level_group_ == alone.level_group_
    assert on_low.level_group_[0]["a"] < on_low.level_group_[0]["b"]
    assert on_all.level_group_ != on_low.level_group_


def test_fit_without_target_raises(two_bands: tuple) -> None:
    frame, _ = two_bands
    with pytest.raises(ValueError, match="target"):
        DefaultRateGrouper().fit(frame)


def test_feature_names_follow_column_and_group(two_bands: tuple) -> None:
    frame, y = two_bands
    frame = frame.assign(OCC=frame["ORG"])
    grouper = DefaultRateGrouper(n_groups=2, min_count=10, smoothing=0).fit(frame, y)
    names = list(grouper.get_feature_names_out())
    assert names[0] == "ORG__g0"
    assert "OCC__g0" in names
    assert len(names) == sum(grouper.n_bins_)


def test_works_on_numpy_object_array(two_bands: tuple) -> None:
    frame, y = two_bands
    array = frame.to_numpy(dtype=object)
    grouper = DefaultRateGrouper(n_groups=2, min_count=10, smoothing=0).fit(array, y)
    assert grouper.transform(array).shape == (len(array), sum(grouper.n_bins_))
    assert list(grouper.get_feature_names_out()) == [
        f"x0__g{i}" for i in range(grouper.n_bins_[0])
    ]


def test_fewer_levels_than_groups_give_one_band_per_level() -> None:
    frame, y = _frame({"a": (500, 0.05), "b": (500, 0.15)})
    grouper = DefaultRateGrouper(n_groups=5, min_count=10, smoothing=0).fit(frame, y)
    assert grouper.n_bins_ == [2]


def test_every_band_including_neutral_has_training_rows() -> None:
    frame, y = _frame(
        {"a": (400, 0.02), "b": (400, 0.05), "c": (400, 0.10), "d": (400, 0.30)}
    )
    grouper = DefaultRateGrouper(n_groups=5, min_count=10, smoothing=0).fit(frame, y)
    counts = grouper.transform(frame).sum(axis=0)
    assert (counts > 0).all()
    assert counts[grouper.neutral_group_[0]] > 0
