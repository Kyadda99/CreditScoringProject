"""KFold vs StratifiedKFold on the production logistic regression.

Both strategies shuffle and split into five folds. Stratification keeps the
default rate of every test fold equal to the training rate; plain KFold lets
it drift with the draw. The comparison runs on the full training split, where
the drift is tiny, and on a small subsample, where it is not.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from comparison import ALL_VARIANTS, build_variant_pipeline
from config import (
    ENGINEERED_FEATURES,
    ML_OUTCOMES_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    RANDOM_STATE,
    REPORT_DIR,
)
from data_loader import DataLoader
from lr_search import PRODUCTION_BASE
from report_plots import plot_fold_spread
from sampling import subsample
from settings import get_training_settings
from trainer import ModelTrainer

logger = logging.getLogger(__name__)

STRATEGIES: tuple[str, ...] = ("kfold", "stratified")
N_SPLITS = 5
FULL_SEEDS: tuple[int, ...] = tuple(RANDOM_STATE + i for i in range(3))
SMALL_SEEDS: tuple[int, ...] = tuple(RANDOM_STATE + i for i in range(10))
SMALL_ROWS = 5000
"""Subsample size: about 400 defaulters, 80 per test fold."""

FOLD_COLUMNS: tuple[str, ...] = (
    "dataset",
    "strategy",
    "seed",
    "fold",
    "n_rows",
    "positive_rate",
    "pr_auc",
    "roc_auc",
)
_SUMMARISED: tuple[str, ...] = ("positive_rate", "pr_auc", "roc_auc")


def make_folds(
    strategy: str, seed: int, n_splits: int = N_SPLITS
) -> KFold | StratifiedKFold:
    """Return a shuffled, seeded splitter.

    Args:
        strategy: One of `STRATEGIES`.
        seed: Shuffle seed.
        n_splits: Number of folds.

    Returns:
        `KFold` or `StratifiedKFold`.

    Raises:
        ValueError: For an unknown strategy.
    """
    if strategy == "kfold":
        return KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    if strategy == "stratified":
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    raise ValueError(f"Unknown strategy {strategy!r}; allowed: {', '.join(STRATEGIES)}")


def fold_table(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    strategy: str,
    seeds: tuple[int, ...],
    dataset: str,
) -> pd.DataFrame:
    """Cross-validate the pipeline once per seed and record every test fold.

    A test fold holding one class only gets NaN for both scores.

    Args:
        pipeline: Unfitted classifier pipeline.
        X: Features.
        y: 0/1 labels.
        strategy: One of `STRATEGIES`.
        seeds: Shuffle seeds, one cross-validation each.
        dataset: Label written to the `dataset` column.

    Returns:
        One row per fold, columns `FOLD_COLUMNS`.
    """
    labels = np.asarray(y)
    rows: list[dict[str, object]] = []
    for seed in seeds:
        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=make_folds(strategy, seed),
            scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc"},
            return_indices=True,
            n_jobs=1,
        )
        for fold, test in enumerate(scores["indices"]["test"]):
            # One class in the fold: ROC-AUC is undefined and average precision
            # returns 0.0, which would read as a real score.
            defined = len(np.unique(labels[test])) == 2
            rows.append(
                {
                    "dataset": dataset,
                    "strategy": strategy,
                    "seed": seed,
                    "fold": fold,
                    "n_rows": len(test),
                    "positive_rate": float(labels[test].mean()),
                    "pr_auc": (
                        float(scores["test_pr_auc"][fold]) if defined else np.nan
                    ),
                    "roc_auc": (
                        float(scores["test_roc_auc"][fold]) if defined else np.nan
                    ),
                }
            )
    return pd.DataFrame(rows, columns=list(FOLD_COLUMNS))


def summary_table(folds: pd.DataFrame) -> pd.DataFrame:
    """Summarise the spread of every metric per dataset and strategy.

    Args:
        folds: Output of `fold_table`, possibly several concatenated.

    Returns:
        One row per (`dataset`, `strategy`).
    """
    grouped = folds.groupby(["dataset", "strategy"], sort=True)
    summary = grouped.size().rename("n_folds").to_frame()
    summary["positive_rate_mean"] = grouped["positive_rate"].mean()
    summary["positive_rate_std"] = grouped["positive_rate"].std()
    summary["positive_rate_min"] = grouped["positive_rate"].min()
    summary["positive_rate_max"] = grouped["positive_rate"].max()
    for metric in _SUMMARISED[1:]:
        summary[f"{metric}_mean"] = grouped[metric].mean()
        summary[f"{metric}_std"] = grouped[metric].std()
    return summary.reset_index()


def cli() -> None:
    """Entry point for `uv run cs-cv-compare`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Compare KFold and StratifiedKFold.")
    parser.add_argument("--no-track", action="store_true")
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args()
    report_dir: Path = args.report_dir
    report_dir.mkdir(parents=True, exist_ok=True)

    loader = DataLoader.from_settings(get_training_settings())
    X_train, _, y_train, _ = loader.split(loader.load())
    groups = loader.model_groups(X_train, ENGINEERED_FEATURES)
    production = next(v for v in ALL_VARIANTS if v.name == PRODUCTION_BASE)
    X_small, y_small = subsample(X_train, y_train, SMALL_ROWS / len(X_train))

    parts = []
    for dataset, X, y, seeds in (
        ("full", X_train, y_train, FULL_SEEDS),
        ("small", X_small, y_small, SMALL_SEEDS),
    ):
        pipeline = build_variant_pipeline(
            production, groups, ENGINEERED_FEATURES, ModelTrainer.positive_ratio(y)
        )
        for strategy in STRATEGIES:
            logger.info("%s / %s on %d rows ...", dataset, strategy, len(X))
            parts.append(fold_table(pipeline, X, y, strategy, seeds, dataset))
    folds = pd.concat(parts, ignore_index=True)
    summary = summary_table(folds)

    folds_csv = report_dir / "cv_strategies_folds.csv"
    summary_csv = report_dir / "cv_strategies.csv"
    folds.to_csv(folds_csv, index=False)
    summary.to_csv(summary_csv, index=False)
    figure = plot_fold_spread(folds, report_dir / "figures" / "cv_strategies.png")
    logger.info("CV strategies:\n%s", summary.to_string(index=False))

    if args.no_track:
        return
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(ML_OUTCOMES_EXPERIMENT_NAME)
    with mlflow.start_run(run_name="cv_strategies"):
        mlflow.log_params(
            {
                "model": PRODUCTION_BASE,
                "n_splits": N_SPLITS,
                "small_rows": len(X_small),
                "full_seeds": len(FULL_SEEDS),
                "small_seeds": len(SMALL_SEEDS),
            }
        )
        for row in summary.itertuples(index=False):
            prefix = f"{row.dataset}__{row.strategy}"
            for column in summary.columns[2:]:
                mlflow.log_metric(f"{prefix}__{column}", float(getattr(row, column)))
        for path in (folds_csv, summary_csv, figure):
            mlflow.log_artifact(str(path))
