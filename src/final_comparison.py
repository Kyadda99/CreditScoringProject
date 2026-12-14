"""Final model comparison: LR variants and other families against tuned XGBoost.

All rows go through `comparison.ComparisonProtocol`: the same split, the same
five folds, and each model at its own out-of-fold threshold. The tuned rows
are rebuilt from files the searches wrote (`lr_search.csv` from
`cs-tune-lr`, the JSON from `cs-tune --no-promote`), so no search is repeated.
Besides the table, the run writes ROC and precision-recall curves and the
champion's permutation importance; the champion is the top row by
out-of-fold PR-AUC, so the test set does not pick it.

Usage:
    uv run cs-final-compare
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from comparison import (
    ALL_VARIANTS,
    COMPARISON_EXPERIMENT_NAME,
    LR_VARIANTS,
    XGBOOST_REFERENCE,
    Variant,
    comparison_table,
    merge_table,
    score_variants,
)
from config import (
    ENGINEERED_FEATURES,
    MLFLOW_TRACKING_URI,
    RANDOM_STATE,
    REPORT_DIR,
)
from data_loader import DataLoader
from lr_search import (
    PRODUCTION_BASE,
    SEARCH_FILE,
    best_search,
    read_search_table,
    tuned_variant,
)
from report_plots import plot_importance, plot_roc_pr
from settings import get_training_settings
from trainer import threaded
from tune import PARAMS_FILE, read_tuned_params

logger = logging.getLogger(__name__)

TABLE_FILE = "final_comparison.csv"
IMPORTANCE_FILE = "champion_importance.csv"

SERVED_XGBOOST = Variant(
    "xgboost__median__onehot__served", "xgboost", "none", "median", "onehot"
)
"""The configuration behind `/score`: XGBoost defaults, no class weights."""

TUNED_LR_NAME = f"{PRODUCTION_BASE}__tuned"
TUNED_XGBOOST_NAME = f"{XGBOOST_REFERENCE.name}__tuned"

STACKED_BASE = "lr__zero_flag__default_rate"
"""0-fill plus missing flags and default-rate grouping in one pipeline."""

STACKED_LR_NAME = f"{STACKED_BASE}__tuned"

CURVE_VARIANTS: tuple[str, ...] = (
    PRODUCTION_BASE,
    TUNED_LR_NAME,
    XGBOOST_REFERENCE.name,
    SERVED_XGBOOST.name,
    TUNED_XGBOOST_NAME,
)
"""Models drawn on the curve figure; the other LR variants would hide them."""

IMPORTANCE_REPEATS = 5


def _production() -> Variant:
    return next(v for v in LR_VARIANTS if v.name == PRODUCTION_BASE)


def tuned_lr_variant(search_csv: Path) -> Variant:
    """Rebuild the tuned LR from the search table `cs-tune-lr` wrote.

    Args:
        search_csv: `lr_search.csv`.

    Returns:
        `lr_search.tuned_variant` of the production LR with the settings of the
        best search, ties broken as in `lr_search.best_search`.
    """
    best = best_search(read_search_table(search_csv))
    return tuned_variant(_production(), best.best_params)


def stacked_lr_variant(search_csv: Path) -> Variant:
    """The levers that did not hurt LR on their own, applied together.

    0-fill plus missing flags, default-rate grouping and the tuned settings;
    the settings were searched on the production pipeline and are reused.

    Args:
        search_csv: `lr_search.csv`.

    Returns:
        A variant named `STACKED_LR_NAME`.
    """
    base = next(v for v in LR_VARIANTS if v.name == STACKED_BASE)
    best = best_search(read_search_table(search_csv))
    return tuned_variant(base, best.best_params)


def tuned_xgboost_variant(params_path: Path) -> Variant:
    """Build the tuned XGBoost row from the search-only JSON.

    Args:
        params_path: File written by `tune.write_tuned_params`.

    Returns:
        A median / one-hot XGBoost variant with the stored parameters and arm.
    """
    stored = read_tuned_params(params_path)
    return Variant(
        TUNED_XGBOOST_NAME,
        "xgboost",
        stored["arm"],
        "median",
        "onehot",
        params=tuple(sorted(stored["params"].items())),
    )


def final_variants(report_dir: Path = REPORT_DIR) -> tuple[Variant, ...]:
    """Every row of the final comparison.

    Args:
        report_dir: Folder holding `lr_search.csv` and the tuned XGBoost JSON.

    Returns:
        `comparison.ALL_VARIANTS` (LR variants, other families, untuned
        XGBoost), then the tuned LR, the stacked LR, the served XGBoost and
        the tuned XGBoost, in that order.
    """
    return (
        *ALL_VARIANTS,
        tuned_lr_variant(report_dir / SEARCH_FILE),
        stacked_lr_variant(report_dir / SEARCH_FILE),
        SERVED_XGBOOST,
        tuned_xgboost_variant(report_dir / PARAMS_FILE),
    )


def champion(table: pd.DataFrame) -> str:
    """Return the variant with the highest out-of-fold PR-AUC."""
    return str(table.loc[table["oof_pr_auc"].idxmax(), "variant"])


def importance_table(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int = IMPORTANCE_REPEATS,
) -> pd.DataFrame:
    """Permutation importance of each input column of a fitted pipeline.

    A column is shuffled and the drop in PR-AUC is recorded; the pipeline
    sees raw columns, so the importances are per API input column.

    Args:
        pipeline: Fitted pipeline.
        X: Held-out features.
        y: Held-out labels.
        n_repeats: Shuffles per column.

    Returns:
        Columns `feature, importance_mean, importance_std`, largest first.
    """
    with threaded():
        result = permutation_importance(
            pipeline,
            X,
            y,
            scoring="average_precision",
            n_repeats=n_repeats,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    return (
        pd.DataFrame(
            {
                "feature": X.columns,
                "importance_mean": result.importances_mean,
                "importance_std": result.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def cli() -> None:
    """Entry point for `uv run cs-final-compare`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Final fair model comparison.")
    parser.add_argument("--variants", nargs="*", default=None)
    parser.add_argument("--no-track", action="store_true")
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args()

    report_dir: Path = args.report_dir
    variants = final_variants(report_dir)
    known = {v.name for v in variants}
    if args.variants:
        unknown = set(args.variants) - known
        if unknown:
            parser.error(f"unknown variants: {', '.join(sorted(unknown))}")
        variants = tuple(v for v in variants if v.name in set(args.variants))

    loader = DataLoader.from_settings(get_training_settings())
    X_train, X_test, y_train, y_test = loader.split(loader.load())
    groups = loader.model_groups(X_train, ENGINEERED_FEATURES)

    track = not args.no_track
    if track:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(COMPARISON_EXPERIMENT_NAME)

    scored = score_variants(
        variants,
        X_train,
        y_train,
        X_test,
        y_test,
        groups,
        ENGINEERED_FEATURES,
        track=track,
    )
    table_path = report_dir / TABLE_FILE
    table = merge_table(
        table_path,
        comparison_table({k: v.metrics for k, v in scored.items()}, variants),
        known,
    )
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(table_path, index=False)
    logger.info("Final comparison:\n%s", table.to_string(index=False))

    artifacts = [table_path]
    figures = report_dir / "figures"
    curves = [name for name in CURVE_VARIANTS if name in scored]
    if curves:
        artifacts.append(
            plot_roc_pr(
                y_test.to_numpy(),
                {name: scored[name].test_proba for name in curves},
                {name: scored[name].metrics["threshold"] for name in curves},
                figures / "final_roc_pr.png",
            )
        )

    best = champion(table)
    if best in scored:
        logger.info("Permutation importance for the champion %s ...", best)
        importance = importance_table(scored[best].pipeline, X_test, y_test)
        importance_path = report_dir / IMPORTANCE_FILE
        importance.to_csv(importance_path, index=False)
        artifacts += [
            importance_path,
            plot_importance(importance, figures / "champion_importance.png"),
        ]
    else:
        logger.warning(
            "Champion %s was not scored in this run; importance skipped.", best
        )

    if track:
        with mlflow.start_run(run_name="final_summary"):
            mlflow.log_params({"champion": best, "n_variants": len(table)})
            for path in artifacts:
                mlflow.log_artifact(str(path))
