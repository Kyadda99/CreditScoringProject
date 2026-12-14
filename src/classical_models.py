"""kNN, a single decision tree and bagging, measured next to random forest.

Four measurements, each on the production preprocessing (median imputation,
one-hot encoding):

- a grid search for kNN (k and the neighbour weighting) and one for the
  decision tree (depth, leaf size, split criterion);
- validation curves: random-forest depth and the number of bagged trees,
  with training and validation PR-AUC and the time each setting costs;
- the fit time of the forest with one core against all cores;
- tree, bagging and random forest under `comparison.ComparisonProtocol`, with
  fit and predict time.

Searches, curves and the core timing use a 25% stratified subsample of the
training split and five stratified folds; the comparison uses the full split.

Usage:
    uv run cs-classical
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, ParameterGrid, cross_validate
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from comparison import (
    CLASSICAL_REFERENCES,
    DEFAULT_PROTOCOL,
    ComparisonProtocol,
    Variant,
    build_variant_pipeline,
    comparison_table,
    score_variants,
)
from config import (
    ENGINEERED_FEATURES,
    ML_OUTCOMES_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    REPORT_DIR,
    FeatureGroups,
)
from data_loader import DataLoader
from report_plots import plot_param_curve
from sampling import subsample
from settings import get_training_settings
from trainer import ModelTrainer, stratified_folds, threaded

logger = logging.getLogger(__name__)

SEARCH_FRACTION = 0.25
CV_SPLITS = 5
SCORING = "average_precision"

KNN_GRID: dict[str, list] = {
    "model__estimator__n_neighbors": [5, 15, 25, 51, 101, 201, 401, 801],
    "model__estimator__weights": ["uniform", "distance"],
}

TREE_GRID: dict[str, list] = {
    "model__max_depth": [4, 6, 8, 10, 12, None],
    "model__min_samples_leaf": [1, 20, 100],
    "model__criterion": ["gini", "entropy"],
}

RF_DEPTHS: list[int] = [2, 4, 6, 8, 12, 16, 24]
BAGGING_ESTIMATORS: list[int] = [1, 5, 10, 25, 50, 100]
N_JOBS_SETTINGS: tuple[int, ...] = (1, -1)

CLI_PROTOCOL: ComparisonProtocol = DEFAULT_PROTOCOL

TREE_FAMILY: tuple[str, ...] = (
    "decision_tree__median__onehot",
    "bagging__median__onehot",
    "random_forest__median__onehot",
)


@dataclass(frozen=True)
class SearchResult:
    """Outcome of one grid search.

    Attributes:
        best_params: Winning grid point, keys as in the grid.
        best_score: Its mean cross-validated PR-AUC.
        cv_results: One row per grid point: `param_*`, `mean_test_score`,
            `std_test_score`, `split*_test_score`, `mean_fit_time`.
        at_edge: Numeric parameters whose best value is the smallest or
            largest tried; see `edge_params`.
    """

    best_params: dict
    best_score: float
    cv_results: pd.DataFrame
    at_edge: tuple[str, ...] = ()


def edge_params(
    best: Mapping[str, object], grid: Mapping[str, list]
) -> tuple[str, ...]:
    """Name the numeric parameters whose best value is an end of their list.

    The optimum may then lie outside the grid. Text values are skipped, as
    are lists with fewer than two numbers. `None` in a list (an unbounded
    `max_depth`) counts as beyond the largest number, so the largest number
    is then not an edge.

    Args:
        best: Winning grid point.
        grid: The grid searched.

    Returns:
        Short parameter names (no step prefix), in grid order.
    """
    edges = []
    for key, values in grid.items():
        numbers = [v for v in values if isinstance(v, int | float)]
        value = best.get(key)
        if len(numbers) < 2 or not isinstance(value, int | float):
            continue
        ends = {min(numbers)} if None in values else {min(numbers), max(numbers)}
        if value in ends:
            edges.append(key.split("__")[-1])
    return tuple(edges)


def reference(model: str) -> Variant:
    """Return the `comparison.CLASSICAL_REFERENCES` row of a family."""
    return next(v for v in CLASSICAL_REFERENCES if v.model == model)


def reference_pipeline(
    model: str,
    groups: FeatureGroups,
    features: tuple[str, ...],
    y: pd.Series,
) -> Pipeline:
    """Build the unfitted reference pipeline of a family.

    Args:
        model: Family name, e.g. `"knn"`.
        groups: Model feature groups.
        features: Derived features to compute.
        y: Labels the pipeline will train on, for the class ratio.

    Returns:
        The pipeline of `reference(model)`.
    """
    ratio = ModelTrainer.positive_ratio(y)
    return build_variant_pipeline(reference(model), groups, features, ratio)


def search(
    model: str,
    grid: Mapping[str, list],
    X: pd.DataFrame,
    y: pd.Series,
    groups: FeatureGroups,
    features: tuple[str, ...],
) -> SearchResult:
    """Grid-search a family's reference pipeline by PR-AUC.

    Args:
        model: Family name.
        grid: Parameter grid with pipeline-step prefixes.
        X: Search features, usually a subsample.
        y: Search labels.
        groups: Model feature groups.
        features: Derived features to compute.

    Returns:
        The best grid point and the per-point results.
    """
    gs = GridSearchCV(
        reference_pipeline(model, groups, features, y),
        dict(grid),
        scoring=SCORING,
        cv=stratified_folds(CV_SPLITS),
        refit=False,
        n_jobs=-1,
    )
    logger.info("Searching %s over %d points ...", model, len(ParameterGrid(grid)))
    # Folds already run on every core; native pools left at one thread per
    # core in each fold made OpenBLAS crash (segfault) under kNN.
    with threaded(), threadpool_limits(limits=1):
        gs.fit(X, y)
    cv_results = pd.DataFrame(gs.cv_results_)
    columns = [
        c
        for c in cv_results
        if c.startswith(("param_", "split"))
        or c in ("mean_test_score", "std_test_score", "mean_fit_time")
    ]
    best = dict(gs.best_params_)
    return SearchResult(
        best_params=best,
        best_score=float(gs.best_score_),
        cv_results=cv_results[columns],
        at_edge=edge_params(best, grid),
    )


def validation_curve_table(
    pipeline: Pipeline,
    param: str,
    values: Sequence,
    X: pd.DataFrame,
    y: pd.Series,
) -> pd.DataFrame:
    """Score one hyperparameter at several values, with training score and time.

    Args:
        pipeline: Unfitted pipeline.
        param: Parameter with its step prefix, e.g. `"model__max_depth"`.
        values: Values to try, in plotting order.
        X: Features.
        y: Labels.

    Returns:
        One row per value. The first column is named after the parameter
        without its prefix; then `cv_pr_auc`, `cv_pr_auc_std`,
        `train_pr_auc`, `fit_seconds` and `score_seconds` (fold means).
    """
    name = param.split("__")[-1]
    rows = []
    for value in values:
        logger.info("Validation curve %s=%s ...", name, value)
        with threaded():
            scores = cross_validate(
                clone(pipeline).set_params(**{param: value}),
                X,
                y,
                cv=stratified_folds(CV_SPLITS),
                scoring=SCORING,
                return_train_score=True,
                n_jobs=1,
            )
        rows.append(
            {
                name: value,
                "cv_pr_auc": float(scores["test_score"].mean()),
                "cv_pr_auc_std": float(scores["test_score"].std()),
                "train_pr_auc": float(scores["train_score"].mean()),
                "fit_seconds": float(scores["fit_time"].mean()),
                "score_seconds": float(scores["score_time"].mean()),
            }
        )
    return pd.DataFrame(rows)


def n_jobs_timing(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Time one fit per `N_JOBS_SETTINGS` value of the model step.

    Args:
        pipeline: Unfitted pipeline whose model takes `n_jobs`.
        X: Features.
        y: Labels.

    Returns:
        Columns `n_jobs` and `fit_seconds`.
    """
    rows = []
    for n_jobs in N_JOBS_SETTINGS:
        fitted = clone(pipeline).set_params(model__n_jobs=n_jobs)
        started = time.perf_counter()
        with threaded():
            fitted.fit(X, y)
        rows.append(
            {"n_jobs": n_jobs, "fit_seconds": float(time.perf_counter() - started)}
        )
    return pd.DataFrame(rows)


def tree_comparison(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    groups: FeatureGroups,
    features: tuple[str, ...],
    protocol: ComparisonProtocol = DEFAULT_PROTOCOL,
    track: bool = True,
) -> pd.DataFrame:
    """Score tree, bagging and random forest under the comparison protocol.

    Args:
        X_train: Training features.
        y_train: Training labels.
        X_test: Test features.
        y_test: Test labels.
        groups: Model feature groups.
        features: Derived features to compute.
        protocol: Scoring rule.
        track: Log one MLflow run per model to the active experiment.

    Returns:
        `comparison.comparison_table` rows, with `fit_seconds` and
        `predict_seconds`.
    """
    variants = tuple(v for v in CLASSICAL_REFERENCES if v.name in TREE_FAMILY)
    scored = score_variants(
        variants,
        X_train,
        y_train,
        X_test,
        y_test,
        groups,
        features,
        protocol=protocol,
        track=track,
    )
    return comparison_table(
        {name: result.metrics for name, result in scored.items()}, variants
    )


def _short(params: Mapping[str, object]) -> dict[str, object]:
    return {key.split("__")[-1]: value for key, value in params.items()}


def cli() -> None:
    """Entry point for `uv run cs-classical`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description="kNN, decision tree and bagging next to random forest."
    )
    parser.add_argument("--no-track", action="store_true")
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args()
    report_dir: Path = args.report_dir
    figures = report_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    loader = DataLoader.from_settings(get_training_settings())
    X_train, X_test, y_train, y_test = loader.split(loader.load())
    groups = loader.model_groups(X_train, ENGINEERED_FEATURES)
    X_search, y_search = subsample(X_train, y_train, SEARCH_FRACTION)
    logger.info("Searches and curves on %d of %d rows.", len(X_search), len(X_train))

    searches = {
        family: search(family, grid, X_search, y_search, groups, ENGINEERED_FEATURES)
        for family, grid in (("knn", KNN_GRID), ("decision_tree", TREE_GRID))
    }
    curves = {
        "random_forest": validation_curve_table(
            reference_pipeline("random_forest", groups, ENGINEERED_FEATURES, y_search),
            "model__max_depth",
            RF_DEPTHS,
            X_search,
            y_search,
        ),
        "bagging": validation_curve_table(
            reference_pipeline("bagging", groups, ENGINEERED_FEATURES, y_search),
            "model__n_estimators",
            BAGGING_ESTIMATORS,
            X_search,
            y_search,
        ),
    }
    cores = n_jobs_timing(
        reference_pipeline("random_forest", groups, ENGINEERED_FEATURES, y_search),
        X_search,
        y_search,
    )

    track = not args.no_track
    if track:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(ML_OUTCOMES_EXPERIMENT_NAME)
    comparison = tree_comparison(
        X_train,
        y_train,
        X_test,
        y_test,
        groups,
        ENGINEERED_FEATURES,
        protocol=CLI_PROTOCOL,
        track=track,
    )

    files = {
        "classical_knn_search.csv": searches["knn"].cv_results,
        "classical_tree_search.csv": searches["decision_tree"].cv_results,
        "classical_rf_depth.csv": curves["random_forest"],
        "classical_bagging_estimators.csv": curves["bagging"],
        "classical_n_jobs.csv": cores,
        "classical_tree_comparison.csv": comparison,
    }
    artifacts = []
    for name, table in files.items():
        table.to_csv(report_dir / name, index=False)
        artifacts.append(report_dir / name)
    for family, param, log_x in (
        ("random_forest", "max_depth", False),
        ("bagging", "n_estimators", True),
    ):
        stem = "rf_depth" if family == "random_forest" else "bagging_estimators"
        artifacts.append(
            plot_param_curve(
                {family: curves[family]},
                figures / f"classical_{stem}.png",
                param=param,
                metric="cv_pr_auc",
                label="PR-AUC",
                log_x=log_x,
                train_metric="train_pr_auc",
            )
        )
    for family, result in searches.items():
        logger.info(
            "Best %s: %s (CV PR-AUC %.4f)",
            family,
            _short(result.best_params),
            result.best_score,
        )
        if result.at_edge:
            logger.warning(
                "Best %s for %s is at the edge of the grid.",
                ", ".join(result.at_edge),
                family,
            )
    logger.info("Tree family:\n%s", comparison.to_string(index=False))

    if not track:
        return
    with mlflow.start_run(run_name="classical_models"):
        mlflow.log_params(
            {
                "search_fraction": SEARCH_FRACTION,
                "search_rows": len(X_search),
                "cv_splits": CV_SPLITS,
                "comparison_cv_splits": CLI_PROTOCOL.cv_splits,
                "knn_grid": str(KNN_GRID),
                "tree_grid": str(TREE_GRID),
                "knn_at_edge": ",".join(searches["knn"].at_edge),
                "tree_at_edge": ",".join(searches["decision_tree"].at_edge),
                **{
                    f"knn_best_{k}": v
                    for k, v in _short(searches["knn"].best_params).items()
                },
                **{
                    f"tree_best_{k}": v
                    for k, v in _short(searches["decision_tree"].best_params).items()
                },
            }
        )
        mlflow.log_metrics(
            {
                "knn_best_cv_pr_auc": searches["knn"].best_score,
                "tree_best_cv_pr_auc": searches["decision_tree"].best_score,
            }
        )
        for path in artifacts:
            mlflow.log_artifact(str(path))
