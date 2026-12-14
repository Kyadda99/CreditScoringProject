"""Interchangeable estimator and imbalance-handling variants.

The two axes the comparison grid varies: estimator family and how the rare
class is handled. Class weighting is expressed differently in scikit-learn and
XGBoost, so each estimator family knows its own form rather than the caller.

The registry lists every family; `DEFAULT_MODELS` is the subset a retrain
runs. kNN, the single tree and bagging are selected explicitly
(`--models` / `CS_MODELS`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from imblearn.over_sampling import SMOTE
from sklearn.base import BaseEstimator
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from config import RANDOM_STATE
from sampling import SubsampledClassifier

KNN_MAX_ROWS = 50_000
"""Rows kNN stores; every prediction compares the query with all of them."""


class EstimatorStrategy(ABC):
    """Estimator family.

    Contract: `build` returns a new, unfitted estimator on every call and
    decides how to express class weighting in its own API.

    Attributes:
        name: Key in `ESTIMATOR_STRATEGIES`, used in the comparison table.
    """

    name: str

    @abstractmethod
    def build(self, *, class_weighted: bool, scale_pos_weight: float) -> BaseEstimator:
        """Create the estimator.

        Args:
            class_weighted: Whether the rare class gets a higher weight.
            scale_pos_weight: Ratio of negatives to positives; relevant only
                for families that express weights as a number.

        Returns:
            An unfitted estimator.
        """


class ImbalanceStrategy(ABC):
    """How class imbalance is handled.

    Contract: an arm either asks the estimator for weights
    (`uses_class_weights`) or adds a sampler (`make_sampler`), never both, or
    the same imbalance would be counted twice.

    Attributes:
        name: Key in `IMBALANCE_STRATEGIES`.
        uses_class_weights: Whether the estimator gets `class_weighted=True`.
    """

    name: str
    uses_class_weights: bool = False

    @abstractmethod
    def make_sampler(self) -> BaseEstimator | None:
        """Return a fresh sampler, or `None` when the arm uses none."""


@dataclass(frozen=True)
class LogisticRegressionStrategy(EstimatorStrategy):
    """Logistic regression: the project baseline."""

    name: str = "logistic_regression"

    def build(self, *, class_weighted: bool, scale_pos_weight: float) -> BaseEstimator:
        """Create the logistic regression. See `EstimatorStrategy.build`."""
        # max_iter=1000: one-hot gives 211 columns and lbfgs does not converge in 100.
        return LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
            class_weight="balanced" if class_weighted else None,
        )


@dataclass(frozen=True)
class RandomForestStrategy(EstimatorStrategy):
    """Random forest with bounded depth."""

    name: str = "random_forest"

    def build(self, *, class_weighted: bool, scale_pos_weight: float) -> BaseEstimator:
        """Create the random forest. See `EstimatorStrategy.build`."""
        # Depth and leaf limits: without them the forest on 246k rows trains
        # slowly, weighs hundreds of MB and overfits rare-class noise.
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=20,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            class_weight="balanced" if class_weighted else None,
        )


@dataclass(frozen=True)
class XGBoostStrategy(EstimatorStrategy):
    """Gradient boosting; expresses class weights as a number, not a label."""

    name: str = "xgboost"

    def build(self, *, class_weighted: bool, scale_pos_weight: float) -> BaseEstimator:
        """Create the XGBoost model. See `EstimatorStrategy.build`."""
        # tree_method="hist": histogram splits, much faster on 246k x 211.
        # eval_metric="aucpr" matches the metric used to pick the champion.
        return XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.1,
            tree_method="hist",
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            scale_pos_weight=scale_pos_weight if class_weighted else 1.0,
        )


@dataclass(frozen=True)
class KNNStrategy(EstimatorStrategy):
    """k nearest neighbours, fitted on a stratified subsample.

    kNN has no class weights: `class_weighted` is ignored, so its
    `class_weight` arm builds the same model as `none`.
    """

    name: str = "knn"

    def build(self, *, class_weighted: bool, scale_pos_weight: float) -> BaseEstimator:
        """Create the subsampled kNN. See `EstimatorStrategy.build`."""
        # k=51: with 8% positives a small k gives probabilities in steps of
        # 1/k, too coarse to rank borderline applicants.
        return SubsampledClassifier(
            KNeighborsClassifier(n_neighbors=51, weights="distance", n_jobs=-1),
            max_rows=KNN_MAX_ROWS,
            random_state=RANDOM_STATE,
        )


@dataclass(frozen=True)
class DecisionTreeStrategy(EstimatorStrategy):
    """A single decision tree with bounded depth."""

    name: str = "decision_tree"

    def build(self, *, class_weighted: bool, scale_pos_weight: float) -> BaseEstimator:
        """Create the decision tree. See `EstimatorStrategy.build`."""
        # An unbounded tree grows until each leaf is pure and memorises the
        # training rows.
        return DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=100,
            random_state=RANDOM_STATE,
            class_weight="balanced" if class_weighted else None,
        )


@dataclass(frozen=True)
class BaggingStrategy(EstimatorStrategy):
    """Bagged decision trees that see every column at every split.

    Random forest adds a random subset of columns per split. The production
    forest also limits depth and grows more trees, so the two strategies
    differ in all three.
    """

    name: str = "bagging"

    def build(self, *, class_weighted: bool, scale_pos_weight: float) -> BaseEstimator:
        """Create the bagging ensemble. See `EstimatorStrategy.build`."""
        # Leaf limit as in the random forest; no depth limit and fewer trees.
        tree = DecisionTreeClassifier(
            min_samples_leaf=20,
            random_state=RANDOM_STATE,
            class_weight="balanced" if class_weighted else None,
        )
        return BaggingClassifier(
            tree,
            n_estimators=50,
            max_samples=1.0,
            max_features=1.0,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )


@dataclass(frozen=True)
class NoImbalanceHandling(ImbalanceStrategy):
    """No correction: the model sees the distribution as it is."""

    name: str = "none"
    uses_class_weights: bool = False

    def make_sampler(self) -> BaseEstimator | None:
        """Uses no sampler."""
        return None


@dataclass(frozen=True)
class ClassWeighting(ImbalanceStrategy):
    """Higher weight for the rare class, expressed in the estimator API."""

    name: str = "class_weight"
    uses_class_weights: bool = True

    def make_sampler(self) -> BaseEstimator | None:
        """Uses no sampler."""
        return None


@dataclass(frozen=True)
class Resampling(ImbalanceStrategy):
    """Synthetic rare-class examples (SMOTE)."""

    name: str = "resample"
    uses_class_weights: bool = False

    def make_sampler(self) -> BaseEstimator | None:
        """Return a fresh SMOTE."""
        # No n_jobs: the parameter was removed from SMOTE in imbalanced-learn 0.12.
        return SMOTE(random_state=RANDOM_STATE)


ESTIMATOR_STRATEGIES: dict[str, EstimatorStrategy] = {
    s.name: s
    for s in (
        LogisticRegressionStrategy(),
        RandomForestStrategy(),
        XGBoostStrategy(),
        KNNStrategy(),
        DecisionTreeStrategy(),
        BaggingStrategy(),
    )
}
"""Algorithm name -> strategy. A new algorithm adds an entry, not a branch."""

DEFAULT_MODELS: tuple[str, ...] = ("logistic_regression", "random_forest", "xgboost")
"""Algorithms a retrain runs when none are named."""

IMBALANCE_STRATEGIES: dict[str, ImbalanceStrategy] = {
    s.name: s for s in (NoImbalanceHandling(), ClassWeighting(), Resampling())
}
"""Arm name -> strategy."""


def get_estimator_strategy(name: str) -> EstimatorStrategy:
    """Return the estimator strategy with the given name.

    Args:
        name: Key from `ESTIMATOR_STRATEGIES`.

    Returns:
        The estimator strategy.

    Raises:
        ValueError: When the name is unknown.
    """
    try:
        return ESTIMATOR_STRATEGIES[name]
    except KeyError:
        allowed = ", ".join(sorted(ESTIMATOR_STRATEGIES))
        raise ValueError(f"Unknown estimator: {name!r}. Allowed: {allowed}.") from None


def get_imbalance_strategy(name: str) -> ImbalanceStrategy:
    """Return the imbalance strategy with the given name.

    Args:
        name: Key from `IMBALANCE_STRATEGIES`.

    Returns:
        The imbalance strategy.

    Raises:
        ValueError: When the name is unknown.
    """
    try:
        return IMBALANCE_STRATEGIES[name]
    except KeyError:
        allowed = ", ".join(sorted(IMBALANCE_STRATEGIES))
        raise ValueError(
            f"Unknown imbalance arm: {name!r}. Allowed: {allowed}."
        ) from None
