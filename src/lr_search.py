"""Logistic regression hyperparameter search: grid vs random.

Both searches tune the same three settings (C, the L1/L2 mix `l1_ratio` and
the class weight) on the same stratified subsample and folds, with the same
budget, so their best scores can be compared. The winning settings are then
scored on the full training split under the comparison protocol, and the
final model's coefficients and odds ratios are exported.
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from joblib import parallel_config
from scipy.stats import loguniform, uniform
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline

from comparison import (
    ALL_VARIANTS,
    COMPARISON_EXPERIMENT_NAME,
    Variant,
    build_variant_pipeline,
    comparison_table,
    score_variants,
)
from config import (
    ENGINEERED_FEATURES,
    MLFLOW_TRACKING_URI,
    PROJECT_ROOT,
    RANDOM_STATE,
    FeatureGroups,
)
from data_loader import DataLoader
from settings import get_training_settings
from trainer import CV_SPLITS, ModelTrainer, stratified_folds
from tune import subsample

logger = logging.getLogger(__name__)

SEARCH_SUBSAMPLE = 0.25
"""Fraction of the training split the searches run on, stratified."""

RANDOM_ITERATIONS = 20
"""Random-search candidates; equal to the grid's 20 cells."""

SEARCH_SOLVER = "saga"
"""The one solver that fits L1, L2 and elastic-net, so every candidate uses it."""

SEARCH_MAX_ITER = 1000
SEARCH_TOL = 1e-3

PRODUCTION_BASE = "lr__median__onehot"
"""The variant whose preprocessing is the production pipeline."""

DEFAULT_REPORT_DIR: Path = PROJECT_ROOT / "models" / "reports"

GRID_SPACE: dict[str, list] = {
    "model__C": [0.001, 0.01, 0.1, 1.0, 10.0],
    "model__l1_ratio": [0.0, 1.0],
    "model__class_weight": [None, "balanced"],
}
"""`l1_ratio` 0 is the L2 penalty, 1 the L1 penalty."""

RANDOM_SPACE: dict[str, object] = {
    "model__C": loguniform(1e-3, 1e1),
    "model__l1_ratio": uniform(0, 1),
    "model__class_weight": [None, "balanced"],
}
"""Values of `l1_ratio` strictly between 0 and 1 are elastic-net."""

_PARAMS = ("C", "l1_ratio", "class_weight")


@dataclass(frozen=True)
class SearchResult:
    """Outcome of one search.

    Attributes:
        method: `"grid"` or `"random"`.
        best_params: Best settings, keys without the `model__` prefix.
        best_score: Mean cross-validated PR-AUC of the best settings.
        n_candidates: Settings evaluated.
        seconds: Wall-clock time of the search.
        cv_results: `cv_results_` of the search as a frame.
    """

    method: str
    best_params: dict[str, object]
    best_score: float
    n_candidates: int
    seconds: float
    cv_results: pd.DataFrame


def search_pipeline(
    base: Variant, groups: FeatureGroups, features: tuple[str, ...], ratio: float
) -> Pipeline:
    """Return the base variant's pipeline with the search solver set.

    Args:
        base: Variant whose preprocessing is searched over.
        groups: Model feature groups.
        features: Derived features.
        ratio: Negatives over positives.

    Returns:
        An unfitted pipeline.
    """
    pipeline = build_variant_pipeline(base, groups, features, ratio)
    return pipeline.set_params(
        model__solver=SEARCH_SOLVER,
        model__max_iter=SEARCH_MAX_ITER,
        model__tol=SEARCH_TOL,
    )


def run_searches(
    X: pd.DataFrame,
    y: pd.Series,
    pipeline: Pipeline,
    *,
    grid: dict[str, list] = GRID_SPACE,
    random_space: dict[str, object] = RANDOM_SPACE,
    n_iter: int = RANDOM_ITERATIONS,
    cv_splits: int = CV_SPLITS,
    n_jobs: int = -1,
) -> dict[str, SearchResult]:
    """Run the grid search and the random search on the same data and folds.

    Args:
        X: Search features.
        y: Search labels.
        pipeline: Unfitted pipeline with a `model` step.
        grid: Grid of `model__*` settings.
        random_space: Distributions or lists of `model__*` settings.
        n_iter: Random-search candidates.
        cv_splits: Stratified folds.
        n_jobs: Parallel fits.

    Returns:
        `{"grid": ..., "random": ...}`.
    """
    common = {
        "scoring": "average_precision",
        "cv": stratified_folds(cv_splits),
        "refit": False,
        "n_jobs": n_jobs,
    }
    searches = {
        "grid": GridSearchCV(pipeline, grid, **common),
        "random": RandomizedSearchCV(
            pipeline,
            random_space,
            n_iter=n_iter,
            random_state=RANDOM_STATE,
            **common,
        ),
    }
    results: dict[str, SearchResult] = {}
    for method, search in searches.items():
        logger.info("Running %s search ...", method)
        started = time.perf_counter()
        # loky worker processes died here with WinError 6 on their queue
        # semaphore (Windows); saga releases the GIL, so threads run in parallel.
        with parallel_config(backend="threading"):
            search.fit(X, y)
        cv_results = pd.DataFrame(search.cv_results_)
        results[method] = SearchResult(
            method=method,
            best_params={
                key.removeprefix("model__"): value
                for key, value in search.best_params_.items()
            },
            best_score=float(search.best_score_),
            n_candidates=len(cv_results),
            seconds=time.perf_counter() - started,
            cv_results=cv_results,
        )
    return results


def best_search(results: dict[str, SearchResult]) -> SearchResult:
    """Return the search with the highest score; a tie goes to the grid."""
    return max(results.values(), key=lambda r: (r.best_score, r.method == "grid"))


def tuned_variant(base: Variant, best_params: dict[str, object]) -> Variant:
    """Build the variant that applies tuned settings to a base variant.

    The class weight becomes the imbalance arm, so the logged arm and the
    model agree.

    Args:
        base: Variant whose preprocessing is kept.
        best_params: Settings from `SearchResult.best_params`.

    Returns:
        A variant named `<base>__tuned`.
    """
    arm = "class_weight" if best_params.get("class_weight") == "balanced" else "none"
    params = {key: value for key, value in best_params.items() if key != "class_weight"}
    params.update(solver=SEARCH_SOLVER, max_iter=SEARCH_MAX_ITER, tol=SEARCH_TOL)
    return Variant(
        f"{base.name}__tuned",
        base.model,
        arm,
        base.imputation,
        base.encoding,
        transform=base.transform,
        selection=base.selection,
        params=tuple(sorted(params.items())),
    )


def search_table(results: dict[str, SearchResult]) -> pd.DataFrame:
    """One row per search: best score, best settings, candidates, seconds."""
    rows = [
        {
            "method": r.method,
            "best_score": r.best_score,
            **{key: r.best_params.get(key) for key in _PARAMS},
            "n_candidates": r.n_candidates,
            "seconds": r.seconds,
        }
        for r in results.values()
    ]
    return pd.DataFrame(
        rows,
        columns=["method", "best_score", *_PARAMS, "n_candidates", "seconds"],
    )


def coefficient_table(fitted: Pipeline) -> pd.DataFrame:
    """Coefficients and odds ratios of a fitted logistic regression pipeline.

    For a standardised column, including the missing-value indicators, the
    odds ratio is per one standard deviation; for an unscaled 0/1 column it
    compares 1 with 0. One-hot levels keep every level next to the intercept,
    so a single level's coefficient is not identified: only differences
    between levels of the same column are meaningful.

    Args:
        fitted: Fitted pipeline ending in a `LogisticRegression` step.

    Returns:
        Columns `feature, coefficient, odds_ratio`; the intercept first, then
        the columns by absolute coefficient, largest first.
    """
    model = fitted.steps[-1][1]
    columns = pd.DataFrame(
        {
            "feature": fitted[:-1].get_feature_names_out(),
            "coefficient": model.coef_[0],
        }
    )
    columns = columns.reindex(
        columns["coefficient"].abs().sort_values(ascending=False).index
    )
    intercept = pd.DataFrame(
        {"feature": ["intercept"], "coefficient": [model.intercept_[0]]}
    )
    table = pd.concat([intercept, columns], ignore_index=True)
    table["odds_ratio"] = np.exp(table["coefficient"])
    return table


def _log_search(result: SearchResult, report_dir: Path) -> None:
    path = report_dir / f"lr_{result.method}_cv_results.csv"
    result.cv_results.to_csv(path, index=False)
    with mlflow.start_run(run_name=f"lr_{result.method}_search"):
        mlflow.log_params(
            {f"best_{key}": value for key, value in result.best_params.items()}
        )
        mlflow.log_metrics(
            {
                "best_cv_pr_auc": result.best_score,
                "n_candidates": float(result.n_candidates),
                "search_seconds": result.seconds,
            }
        )
        mlflow.log_artifact(str(path))


def cli() -> None:
    """Entry point for `uv run cs-tune-lr`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    names = [v.name for v in ALL_VARIANTS if v.model == "logistic_regression"]
    parser = argparse.ArgumentParser(description="Tune logistic regression.")
    parser.add_argument(
        "--base",
        nargs="*",
        choices=names,
        default=[],
        help="Extra variants the tuned settings are also scored on.",
    )
    parser.add_argument("--no-track", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_REPORT_DIR)
    args = parser.parse_args()

    loader = DataLoader.from_settings(get_training_settings())
    X_train, X_test, y_train, y_test = loader.split(loader.load())
    groups = loader.model_groups(X_train, ENGINEERED_FEATURES)
    by_name = {v.name: v for v in ALL_VARIANTS}
    production = by_name[PRODUCTION_BASE]

    track = not args.no_track
    if track:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(COMPARISON_EXPERIMENT_NAME)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    X_search, y_search = subsample(X_train, y_train, SEARCH_SUBSAMPLE)
    pipeline = search_pipeline(
        production,
        groups,
        ENGINEERED_FEATURES,
        ModelTrainer.positive_ratio(y_search),
    )
    searches = run_searches(X_search, y_search, pipeline)
    if track:
        for result in searches.values():
            _log_search(result, args.output_dir)
    searches_csv = args.output_dir / "lr_search.csv"
    search_table(searches).to_csv(searches_csv, index=False)
    winner = best_search(searches)
    logger.info("Best search: %s %s", winner.method, winner.best_params)

    bases = [production, *(by_name[n] for n in args.base if n != PRODUCTION_BASE)]
    variants = tuple(tuned_variant(base, winner.best_params) for base in bases)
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
    tuned = comparison_table({k: v.metrics for k, v in scored.items()}, variants)
    tuned_csv = args.output_dir / "lr_tuned.csv"
    tuned.to_csv(tuned_csv, index=False)

    final = tuned.loc[0, "variant"]
    coefficients_csv = args.output_dir / "lr_coefficients.csv"
    coefficient_table(scored[final].pipeline).to_csv(coefficients_csv, index=False)
    logger.info("Tuned variants:\n%s", tuned.to_string(index=False))
    if track:
        with mlflow.start_run(run_name="lr_tuning_summary"):
            mlflow.log_param("final_variant", final)
            for path in (searches_csv, tuned_csv, coefficients_csv):
                mlflow.log_artifact(str(path))
