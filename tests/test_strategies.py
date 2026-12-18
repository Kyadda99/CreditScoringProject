"""Estimator strategy and imbalance strategy contract."""

from __future__ import annotations

import pytest
from imblearn.over_sampling import SMOTE

from config import RANDOM_STATE
from strategies import (
    DEFAULT_MODELS,
    ESTIMATOR_STRATEGIES,
    IMBALANCE_STRATEGIES,
    KNN_MAX_ROWS,
    EstimatorStrategy,
    ImbalanceStrategy,
    get_estimator_strategy,
    get_imbalance_strategy,
)


def test_registries_cover_the_documented_names() -> None:
    assert set(ESTIMATOR_STRATEGIES) == {
        "logistic_regression",
        "random_forest",
        "xgboost",
        "knn",
        "decision_tree",
        "bagging",
    }
    assert set(IMBALANCE_STRATEGIES) == {"none", "class_weight", "resample"}


def test_unknown_names_are_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown estimator"):
        get_estimator_strategy("magic_forest")
    with pytest.raises(ValueError, match="Unknown imbalance arm"):
        get_imbalance_strategy("undersample")


def test_class_weight_arm_sets_estimator_specific_parameter() -> None:
    weighted = {
        name: s.build(class_weighted=True, scale_pos_weight=11.39)
        for name, s in ESTIMATOR_STRATEGIES.items()
    }
    assert weighted["logistic_regression"].class_weight == "balanced"
    assert weighted["random_forest"].class_weight == "balanced"
    assert weighted["xgboost"].scale_pos_weight == pytest.approx(11.39)
    assert weighted["decision_tree"].class_weight == "balanced"
    assert weighted["bagging"].estimator.class_weight == "balanced"

    plain = {
        name: s.build(class_weighted=False, scale_pos_weight=11.39)
        for name, s in ESTIMATOR_STRATEGIES.items()
    }
    assert plain["logistic_regression"].class_weight is None
    assert plain["random_forest"].class_weight is None
    assert plain["xgboost"].scale_pos_weight == pytest.approx(1.0)
    assert plain["decision_tree"].class_weight is None
    assert plain["bagging"].estimator.class_weight is None


def test_knn_ignores_class_weighting() -> None:
    """Without class weights in kNN, both arms build the same model."""
    knn = get_estimator_strategy("knn")
    weighted = knn.build(class_weighted=True, scale_pos_weight=11.39)
    plain = knn.build(class_weighted=False, scale_pos_weight=11.39)
    assert repr(weighted.get_params()) == repr(plain.get_params())


def test_only_the_resample_arm_produces_a_sampler() -> None:
    assert get_imbalance_strategy("none").make_sampler() is None
    assert get_imbalance_strategy("class_weight").make_sampler() is None
    sampler = get_imbalance_strategy("resample").make_sampler()
    assert isinstance(sampler, SMOTE)
    assert sampler.random_state == RANDOM_STATE


def test_only_the_class_weight_arm_asks_for_weights() -> None:
    assert get_imbalance_strategy("class_weight").uses_class_weights is True
    assert get_imbalance_strategy("none").uses_class_weights is False
    assert get_imbalance_strategy("resample").uses_class_weights is False


def test_each_build_returns_a_fresh_instance() -> None:
    strategy = get_estimator_strategy("xgboost")
    first = strategy.build(class_weighted=False, scale_pos_weight=1.0)
    second = strategy.build(class_weighted=False, scale_pos_weight=1.0)
    assert first is not second


def test_estimator_parameters_are_pinned() -> None:
    """Champion base parameters; changing these changes the model metrics."""
    logreg = get_estimator_strategy("logistic_regression").build(
        class_weighted=False, scale_pos_weight=1.0
    )
    assert logreg.max_iter == 1000
    assert logreg.random_state == RANDOM_STATE

    forest = get_estimator_strategy("random_forest").build(
        class_weighted=False, scale_pos_weight=1.0
    )
    assert (forest.n_estimators, forest.max_depth, forest.min_samples_leaf) == (
        200,
        12,
        20,
    )

    xgb = get_estimator_strategy("xgboost").build(
        class_weighted=False, scale_pos_weight=1.0
    )
    assert (xgb.n_estimators, xgb.max_depth) == (300, 5)
    assert xgb.learning_rate == pytest.approx(0.1)
    assert xgb.tree_method == "hist"
    assert xgb.eval_metric == "aucpr"


def test_every_family_is_seeded() -> None:
    """Reproducibility rests on one seed in every estimator family."""
    for name in ESTIMATOR_STRATEGIES:
        estimator = get_estimator_strategy(name).build(
            class_weighted=False, scale_pos_weight=1.0
        )
        assert estimator.random_state == RANDOM_STATE, name


def test_each_family_builds_its_own_estimator_type() -> None:
    from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier
    from xgboost import XGBClassifier

    from sampling import SubsampledClassifier

    build = {
        name: strategy.build(class_weighted=False, scale_pos_weight=1.0)
        for name, strategy in ESTIMATOR_STRATEGIES.items()
    }
    assert isinstance(build["logistic_regression"], LogisticRegression)
    assert isinstance(build["random_forest"], RandomForestClassifier)
    assert isinstance(build["xgboost"], XGBClassifier)
    assert isinstance(build["decision_tree"], DecisionTreeClassifier)
    assert isinstance(build["bagging"], BaggingClassifier)
    assert isinstance(build["bagging"].estimator, DecisionTreeClassifier)
    assert isinstance(build["knn"], SubsampledClassifier)
    assert isinstance(build["knn"].estimator, KNeighborsClassifier)


def test_registry_order_is_the_grid_order() -> None:
    """Registry order drives the grid and breaks ties when picking a champion."""
    assert list(ESTIMATOR_STRATEGIES) == [
        "logistic_regression",
        "random_forest",
        "xgboost",
        "knn",
        "decision_tree",
        "bagging",
    ]
    assert list(IMBALANCE_STRATEGIES) == ["none", "class_weight", "resample"]


def test_samplers_are_fresh_instances() -> None:
    strategy = get_imbalance_strategy("resample")
    assert strategy.make_sampler() is not strategy.make_sampler()


def test_default_models_are_the_production_three() -> None:
    """The extra families are opt-in; retraining runs only these."""
    assert DEFAULT_MODELS == ("logistic_regression", "random_forest", "xgboost")
    assert set(DEFAULT_MODELS) <= set(ESTIMATOR_STRATEGIES)


def test_new_family_parameters_are_pinned() -> None:
    knn = get_estimator_strategy("knn").build(
        class_weighted=False, scale_pos_weight=1.0
    )
    assert knn.max_rows == KNN_MAX_ROWS == 50_000
    assert (knn.estimator.n_neighbors, knn.estimator.weights) == (51, "distance")

    tree = get_estimator_strategy("decision_tree").build(
        class_weighted=False, scale_pos_weight=1.0
    )
    assert (tree.max_depth, tree.min_samples_leaf) == (8, 100)

    bagging = get_estimator_strategy("bagging").build(
        class_weighted=False, scale_pos_weight=1.0
    )
    assert (bagging.n_estimators, bagging.max_samples, bagging.max_features) == (
        50,
        1.0,
        1.0,
    )
    assert bagging.estimator.min_samples_leaf == 20
    assert bagging.estimator.max_features is None
    assert bagging.estimator.random_state == RANDOM_STATE


def test_incomplete_estimator_strategy_cannot_be_instantiated() -> None:
    class NoBuild(EstimatorStrategy):
        name = "no-build"

    with pytest.raises(TypeError, match="abstract"):
        NoBuild()  # type: ignore[abstract]


def test_incomplete_imbalance_strategy_cannot_be_instantiated() -> None:
    class NoSampler(ImbalanceStrategy):
        name = "no-sampler"

    with pytest.raises(TypeError, match="abstract"):
        NoSampler()  # type: ignore[abstract]
