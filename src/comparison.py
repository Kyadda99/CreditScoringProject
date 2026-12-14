"""Model comparison under one protocol.

Every variant is scored the same way: the same training split, the same
seeded stratified folds, and a decision threshold chosen for that variant from
its own out-of-fold probabilities by the cost rule (`10*FN + 1*FP`). The test
set is scored once, at that threshold. A model scored at a threshold chosen for
another model, or at 0.5, would be compared on calibration, not on ranking.
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from config import (
    ENGINEERED_FEATURES,
    MLFLOW_TRACKING_URI,
    REPORT_DIR,
    FeatureGroups,
)
from data_loader import DataLoader
from evaluation import evaluate
from preprocessing import ENCODINGS, IMPUTATIONS
from preprocessor import Preprocessor
from settings import get_training_settings
from trainer import (
    CV_SPLITS,
    ModelTrainer,
    out_of_fold_threshold,
    stratified_folds,
    threaded,
)

logger = logging.getLogger(__name__)

COMPARISON_EXPERIMENT_NAME = "credit-scoring-lr-rework"
"""A separate experiment so variant runs do not mix with the grid."""

DEFAULT_OUTPUT: Path = REPORT_DIR / "lr_comparison.csv"

METRIC_COLUMNS: tuple[str, ...] = (
    "oof_pr_auc",
    "roc_auc",
    "pr_auc",
    "precision",
    "recall",
    "f1",
    "threshold",
    "expected_cost",
    "n_columns",
    "fit_seconds",
    "predict_seconds",
)

TABLE_COLUMNS: tuple[str, ...] = (
    "variant",
    "model",
    "imputation",
    "encoding",
    "transform",
    "selection",
    *METRIC_COLUMNS,
)


@dataclass(frozen=True)
class Variant:
    """One row of the comparison.

    Attributes:
        name: Run name and table key.
        model: Key in `ESTIMATOR_STRATEGIES`.
        arm: Key in `IMBALANCE_STRATEGIES`.
        imputation: One of `preprocessing.IMPUTATIONS`.
        encoding: One of `preprocessing.ENCODINGS`.
        transform: One of `preprocessing.TRANSFORMS`.
        selection: One of `preprocessor.SELECTIONS`.
        params: Estimator parameters set on the `model` step.
    """

    name: str
    model: str
    arm: str
    imputation: str
    encoding: str
    transform: str = "none"
    selection: str = "none"
    params: tuple[tuple[str, object], ...] = ()


IMPUTATION_ENCODING_VARIANTS: tuple[Variant, ...] = tuple(
    Variant(
        f"lr__{imputation}__{encoding}",
        "logistic_regression",
        "class_weight",
        imputation,
        encoding,
    )
    for imputation, encoding in product(IMPUTATIONS, ENCODINGS)
)

TRANSFORM_SELECTION_VARIANTS: tuple[Variant, ...] = (
    Variant(
        "lr__median__onehot__boxcox",
        "logistic_regression",
        "class_weight",
        "median",
        "onehot",
        transform="boxcox",
    ),
    Variant(
        "lr__median__onehot__select",
        "logistic_regression",
        "class_weight",
        "median",
        "onehot",
        selection="significance",
    ),
    Variant(
        "lr__median__onehot__boxcox__select",
        "logistic_regression",
        "class_weight",
        "median",
        "onehot",
        transform="boxcox",
        selection="significance",
    ),
)
"""One change each from the production LR (`lr__median__onehot`)."""

LR_VARIANTS: tuple[Variant, ...] = (
    *IMPUTATION_ENCODING_VARIANTS,
    *TRANSFORM_SELECTION_VARIANTS,
)

XGBOOST_REFERENCE = Variant(
    "xgboost__median__onehot", "xgboost", "class_weight", "median", "onehot"
)

CLASSICAL_REFERENCES: tuple[Variant, ...] = (
    Variant("knn__median__onehot", "knn", "none", "median", "onehot"),
    *(
        Variant(f"{model}__median__onehot", model, "class_weight", "median", "onehot")
        for model in ("decision_tree", "bagging", "random_forest")
    ),
)
"""Other families on the production preprocessing; kNN has no class weights."""

ALL_VARIANTS: tuple[Variant, ...] = (
    *LR_VARIANTS,
    *CLASSICAL_REFERENCES,
    XGBOOST_REFERENCE,
)


def build_variant_pipeline(
    variant: Variant,
    groups: FeatureGroups,
    features: tuple[str, ...],
    ratio: float,
) -> Pipeline:
    """Return the unfitted pipeline a variant describes.

    Args:
        variant: The variant.
        groups: Model feature groups.
        features: Derived features to compute.
        ratio: Negatives over positives, for class weighting.

    Returns:
        An unfitted pipeline, with `variant.params` set on the `model` step.
    """
    pipeline = _variant_trainer(variant, groups, features).pipeline_for(
        variant.model, variant.arm, ratio
    )
    if variant.params:
        pipeline.set_params(**{f"model__{key}": value for key, value in variant.params})
    return pipeline


def _variant_trainer(
    variant: Variant, groups: FeatureGroups, features: tuple[str, ...]
) -> ModelTrainer:
    preprocessor = Preprocessor(
        groups,
        features,
        imputation=variant.imputation,
        encoding=variant.encoding,
        transform=variant.transform,
        selection=variant.selection,
    )
    return ModelTrainer(preprocessor, track=False)


@dataclass(frozen=True)
class ScoredModel:
    """One variant after scoring.

    Attributes:
        metrics: See `ComparisonProtocol.score`.
        pipeline: The pipeline fitted on the full training split.
        test_proba: Its default probabilities on the test set.
    """

    metrics: dict[str, float]
    pipeline: Pipeline
    test_proba: np.ndarray


@dataclass(frozen=True)
class ComparisonProtocol:
    """The scoring rule every variant goes through.

    Attributes:
        cv_splits: Number of stratified folds for the out-of-fold threshold.
    """

    cv_splits: int = CV_SPLITS

    def folds(self) -> StratifiedKFold:
        """Return the folds; identical for every variant."""
        return stratified_folds(self.cv_splits)

    def score(
        self,
        pipeline: Pipeline,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> dict[str, float]:
        """Return the metrics of `fit_and_score`."""
        return self.fit_and_score(pipeline, X_train, y_train, X_test, y_test).metrics

    def fit_and_score(
        self,
        pipeline: Pipeline,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> ScoredModel:
        """Score one unfitted pipeline and keep the fitted model.

        Args:
            pipeline: Unfitted pipeline.
            X_train: Training features.
            y_train: Training labels.
            X_test: Test features.
            y_test: Test labels.

        Returns:
            Test metrics at the out-of-fold threshold, plus `oof_roc_auc`,
            `oof_pr_auc`, `oof_cost`, `fit_seconds`, `predict_seconds` (on
            the test set) and `n_columns` (the model's input width, after any
            selection step).
        """
        threshold, oof_cost, oof_proba = out_of_fold_threshold(
            pipeline, X_train, y_train, self.folds()
        )
        fitted = clone(pipeline)
        started = time.perf_counter()
        fitted.fit(X_train, y_train)
        elapsed = time.perf_counter() - started

        started = time.perf_counter()
        test_proba = fitted.predict_proba(X_test)[:, 1]
        predict_seconds = time.perf_counter() - started
        metrics = evaluate(y_test.to_numpy(), test_proba, threshold=threshold)
        metrics.update(
            {
                "oof_roc_auc": float(roc_auc_score(y_train, oof_proba)),
                "oof_pr_auc": float(average_precision_score(y_train, oof_proba)),
                "oof_cost": float(oof_cost),
                "fit_seconds": float(elapsed),
                "predict_seconds": float(predict_seconds),
                "n_columns": float(fitted.named_steps["model"].n_features_in_),
            }
        )
        return ScoredModel(metrics, fitted, test_proba)


DEFAULT_PROTOCOL = ComparisonProtocol()


def score_variants(
    variants: tuple[Variant, ...],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    groups: FeatureGroups,
    features: tuple[str, ...],
    protocol: ComparisonProtocol = DEFAULT_PROTOCOL,
    track: bool = True,
) -> dict[str, ScoredModel]:
    """Score every variant under the protocol and keep the fitted models.

    Args:
        variants: Variants to score.
        X_train: Training features.
        y_train: Training labels.
        X_test: Test features.
        y_test: Test labels.
        groups: Model feature groups.
        features: Derived features to compute.
        protocol: Scoring rule.
        track: Log one MLflow run per variant to the active experiment.

    Returns:
        `{variant name: scored model}`.
    """
    ratio = ModelTrainer.positive_ratio(y_train)
    results: dict[str, ScoredModel] = {}
    for variant in variants:
        logger.info("Scoring %s ...", variant.name)
        pipeline = build_variant_pipeline(variant, groups, features, ratio)
        # Bagging and kNN parallelise through joblib; see `trainer.threaded`.
        with threaded():
            scored = protocol.fit_and_score(pipeline, X_train, y_train, X_test, y_test)
        results[variant.name] = scored
        metrics = scored.metrics
        logger.info(
            "  %-28s PR-AUC=%.4f ROC-AUC=%.4f recall=%.4f threshold=%.4f",
            variant.name,
            metrics["pr_auc"],
            metrics["roc_auc"],
            metrics["recall"],
            metrics["threshold"],
        )
        if track:
            trainer = _variant_trainer(variant, groups, features)
            with mlflow.start_run(run_name=variant.name):
                mlflow.log_params(
                    {
                        **trainer.run_params(variant.model, variant.arm, ratio),
                        "imputation": variant.imputation,
                        "encoding": variant.encoding,
                        "transform": variant.transform,
                        "selection": variant.selection,
                        "cv_splits": protocol.cv_splits,
                        **dict(variant.params),
                    }
                )
                mlflow.log_metrics(metrics)
    return results


def run_comparison(
    variants: tuple[Variant, ...],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    groups: FeatureGroups,
    features: tuple[str, ...],
    protocol: ComparisonProtocol = DEFAULT_PROTOCOL,
    track: bool = True,
) -> dict[str, dict[str, float]]:
    """Score every variant under the protocol; see `score_variants`.

    Returns:
        `{variant name: metrics}`.
    """
    scored = score_variants(
        variants, X_train, y_train, X_test, y_test, groups, features, protocol, track
    )
    return {name: model.metrics for name, model in scored.items()}


def comparison_table(
    results: dict[str, dict[str, float]], variants: tuple[Variant, ...]
) -> pd.DataFrame:
    """Turn `run_comparison` output into a table, descending by out-of-fold PR-AUC.

    The order uses training-side scores only, so picking the top row does
    not select a variant on the test set.

    Args:
        results: Output of `run_comparison`.
        variants: The variants scored.

    Returns:
        One row per variant, columns `TABLE_COLUMNS`.
    """
    by_name = {v.name: v for v in variants}
    rows = [
        {
            "variant": name,
            "model": by_name[name].model,
            "imputation": by_name[name].imputation,
            "encoding": by_name[name].encoding,
            "transform": by_name[name].transform,
            "selection": by_name[name].selection,
            **{c: metrics.get(c) for c in METRIC_COLUMNS},
        }
        for name, metrics in results.items()
    ]
    return (
        pd.DataFrame(rows, columns=list(TABLE_COLUMNS))
        .sort_values("oof_pr_auc", ascending=False)
        .reset_index(drop=True)
    )


def merge_table(path: Path, new: pd.DataFrame, known: set[str]) -> pd.DataFrame:
    """Merge freshly scored rows into a table saved earlier.

    Rows of the saved table whose variant was scored again are replaced; rows
    of other known variants are kept, so a run on a subset of variants does
    not drop them. Rows of variants that no longer exist are dropped.

    Args:
        path: CSV written earlier; missing means nothing to merge.
        new: Rows from this run, columns `TABLE_COLUMNS`.
        known: Names of every variant the command can score.

    Returns:
        The merged table, descending by out-of-fold PR-AUC.
    """
    if not path.is_file():
        return new
    kept = pd.read_csv(path)
    kept = kept[kept["variant"].isin(known) & ~kept["variant"].isin(new["variant"])]
    if kept.empty:
        return new
    return (
        pd.concat([kept, new], ignore_index=True)[list(TABLE_COLUMNS)]
        .sort_values("oof_pr_auc", ascending=False)
        .reset_index(drop=True)
    )


def cli() -> None:
    """Entry point for `uv run cs-compare`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    names = [v.name for v in ALL_VARIANTS]
    parser = argparse.ArgumentParser(description="Compare model variants fairly.")
    parser.add_argument("--variants", nargs="*", choices=names, default=names)
    parser.add_argument("--no-track", action="store_true")
    parser.add_argument("--no-engineered", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.no_engineered and args.output == DEFAULT_OUTPUT:
        parser.error("--no-engineered needs its own --output")

    variants = tuple(v for v in ALL_VARIANTS if v.name in set(args.variants))
    features = () if args.no_engineered else ENGINEERED_FEATURES
    loader = DataLoader.from_settings(get_training_settings())
    X_train, X_test, y_train, y_test = loader.split(loader.load())
    groups = loader.model_groups(X_train, features)

    track = not args.no_track
    if track:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(COMPARISON_EXPERIMENT_NAME)

    results = run_comparison(
        variants, X_train, y_train, X_test, y_test, groups, features, track=track
    )
    table = merge_table(args.output, comparison_table(results, variants), set(names))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    logger.info("Comparison table:\n%s", table.to_string(index=False))
    if track:
        with mlflow.start_run(run_name="summary"):
            mlflow.log_artifact(str(args.output))
