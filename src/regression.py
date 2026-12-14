"""Regression track: predicting the loan annuity from the application.

The target `AMT_ANNUITY` is removed from the inputs together with every
derived feature computed from it, and the default label is dropped as well
because it is known only after the loan. The same feature engineering and
preprocessing as the classifier run inside one pipeline, plus the Box-Cox /
Yeo-Johnson transform of the numeric columns. Linear models are fitted on
log(annuity), which is close to symmetric where the raw amount is
right-skewed; predictions are returned in currency.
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
from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline

from config import (
    DROPPED_COLUMNS,
    ENGINEERED_FEATURES,
    ID_COLUMN,
    ML_OUTCOMES_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    RANDOM_STATE,
    REPORT_DIR,
    TARGET,
    FeatureGroups,
    split_feature_groups,
)
from data_loader import DataLoader
from evaluation import evaluate_regression
from features import FeatureEngineer
from features.ratios import RATIO_SOURCES
from preprocessor import Preprocessor
from report_plots import plot_param_curve, plot_residuals
from settings import get_training_settings
from trainer import threaded

logger = logging.getLogger(__name__)

REGRESSION_TARGET = "AMT_ANNUITY"

REGRESSION_FEATURES: tuple[str, ...] = tuple(
    name
    for name in ENGINEERED_FEATURES
    if REGRESSION_TARGET not in RATIO_SOURCES.get(name, ())
)
"""Derived features that do not read the target."""

MODELS: tuple[str, ...] = ("linear_raw", "linear", "ridge", "lasso")
"""`linear_raw` is least squares on the raw annuity; the others use its log."""

LOG_TARGET_MODELS: frozenset[str] = frozenset({"linear", "ridge", "lasso"})

DEFAULT_ALPHAS: dict[str, float] = {"ridge": 1.0, "lasso": 1e-3}
LASSO_MAX_ITER = 5000

RIDGE_ALPHAS: tuple[float, ...] = tuple(float(a) for a in np.logspace(-1, 5, 7))
LASSO_ALPHAS: tuple[float, ...] = tuple(float(a) for a in np.logspace(-5, -1, 5))
ALPHA_GRIDS: dict[str, tuple[float, ...]] = {
    "ridge": RIDGE_ALPHAS,
    "lasso": LASSO_ALPHAS,
}
"""Searched alphas. Features are standardised and the target is log(annuity),
so the useful Lasso range is far below Ridge's."""

CV_SPLITS = 5

SEARCH_FRACTION = 0.25
"""Share of the training split the alpha search runs on; final fits use all."""

RESULT_COLUMNS: tuple[str, ...] = (
    "model",
    "log_target",
    "alpha",
    "r2",
    "rmse",
    "mae",
    "train_r2",
    "n_nonzero",
    "fit_seconds",
)


def regression_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split the frame for the regression, without stratification.

    Rows whose target is missing or not positive are dropped: the log target
    is undefined there.

    Args:
        df: Raw frame with the target column.
        test_size: Test set fraction.
        random_state: Split seed.

    Returns:
        `(X_train, X_test, y_train, y_test)`; X holds neither the target, the
        default label nor the id.
    """
    frame = df[df[REGRESSION_TARGET] > 0]
    y = frame[REGRESSION_TARGET]
    X = frame.drop(columns=[REGRESSION_TARGET, TARGET, ID_COLUMN], errors="ignore")
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def regression_groups(X_train: pd.DataFrame) -> FeatureGroups:
    """Return the feature groups of the regression, derived after engineering.

    Args:
        X_train: Raw training frame without the target.

    Returns:
        The groups that drive the `ColumnTransformer`.
    """
    engineered = FeatureEngineer(features=REGRESSION_FEATURES).fit_transform(X_train)
    return split_feature_groups(engineered, dropped=DROPPED_COLUMNS)


def _estimator(model: str, alpha: float | None) -> BaseEstimator:
    if model in ("linear_raw", "linear"):
        regressor: BaseEstimator = LinearRegression()
    elif model == "ridge":
        regressor = Ridge(alpha=DEFAULT_ALPHAS["ridge"] if alpha is None else alpha)
    else:
        regressor = Lasso(
            alpha=DEFAULT_ALPHAS["lasso"] if alpha is None else alpha,
            max_iter=LASSO_MAX_ITER,
            random_state=RANDOM_STATE,
        )
    if model not in LOG_TARGET_MODELS:
        return regressor
    return TransformedTargetRegressor(
        regressor=regressor, func=np.log, inverse_func=np.exp
    )


def build_regression_pipeline(
    model: str, groups: FeatureGroups, alpha: float | None = None
) -> Pipeline:
    """Return an unfitted regression pipeline.

    Args:
        model: One of `MODELS`.
        groups: Feature groups from `regression_groups`.
        alpha: Regularisation strength for `ridge` and `lasso`; ignored by
            the unregularised models.

    Returns:
        Features, preprocessing and the estimator in one pipeline.

    Raises:
        ValueError: For an unknown model.
    """
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}; allowed: {', '.join(MODELS)}")
    # Without the power transform a heavy-tailed column (income up to 160
    # standard deviations out) adds several log-units, and exp() explodes.
    preprocessor = Preprocessor(groups, REGRESSION_FEATURES, transform="boxcox")
    return preprocessor.build_pipeline(estimator=_estimator(model, alpha))


def regression_folds(n_splits: int = CV_SPLITS, seed: int = RANDOM_STATE) -> KFold:
    """Return shuffled, seeded folds; a continuous target has no class to stratify.

    Args:
        n_splits: Number of folds.
        seed: Shuffle seed.

    Returns:
        A `KFold`.
    """
    return KFold(n_splits=n_splits, shuffle=True, random_state=seed)


@dataclass(frozen=True)
class AlphaSearch:
    """Result of one alpha search.

    Attributes:
        model: `ridge` or `lasso`.
        best_alpha: Alpha with the lowest cross-validated RMSE.
        at_edge: The best alpha is the smallest or largest searched, so the
            optimum may lie outside the grid.
        cv_results: Columns `alpha, cv_rmse, cv_rmse_std`, sorted by alpha.
    """

    model: str
    best_alpha: float
    at_edge: bool
    cv_results: pd.DataFrame


def tune_alpha(
    model: str,
    X: pd.DataFrame,
    y: pd.Series,
    groups: FeatureGroups,
    alphas: tuple[float, ...],
    cv: KFold | None = None,
) -> AlphaSearch:
    """Search the regularisation strength by grid search on RMSE in currency.

    Preprocessing is refitted inside every fold.

    Args:
        model: `ridge` or `lasso`.
        X: Training features.
        y: Training target.
        groups: Feature groups.
        alphas: Values to try.
        cv: Folds; defaults to `regression_folds()`.

    Returns:
        The search result.
    """
    search = GridSearchCV(
        build_regression_pipeline(model, groups),
        {"model__regressor__alpha": list(alphas)},
        cv=cv or regression_folds(),
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        refit=False,
    )
    with threaded():
        search.fit(X, y)
    results = search.cv_results_
    table = (
        pd.DataFrame(
            {
                "alpha": np.asarray(
                    results["param_model__regressor__alpha"], dtype=float
                ),
                "cv_rmse": -np.asarray(results["mean_test_score"], dtype=float),
                "cv_rmse_std": np.asarray(results["std_test_score"], dtype=float),
            }
        )
        .sort_values("alpha")
        .reset_index(drop=True)
    )
    best = float(search.best_params_["model__regressor__alpha"])
    return AlphaSearch(
        model=model,
        best_alpha=best,
        at_edge=best in (min(alphas), max(alphas)),
        cv_results=table,
    )


@dataclass(frozen=True)
class RegressionResult:
    """One fitted regression model and its held-out scores.

    Attributes:
        model: Name from `MODELS`.
        alpha: Regularisation strength, `None` for unregularised models.
        metrics: `evaluate_regression` on test plus `train_r2`, `n_nonzero`
            (coefficients other than zero) and `fit_seconds`.
        pipeline: The pipeline fitted on the training split.
        test_pred: Test predictions in currency.
    """

    model: str
    alpha: float | None
    metrics: dict[str, float]
    pipeline: Pipeline
    test_pred: np.ndarray


def _linear_model(pipeline: Pipeline) -> BaseEstimator:
    model = pipeline.named_steps["model"]
    return model.regressor_ if isinstance(model, TransformedTargetRegressor) else model


def fit_and_evaluate(
    alphas: dict[str, float | None],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    groups: FeatureGroups,
) -> dict[str, RegressionResult]:
    """Fit each model on the training split and score it on the test split.

    Args:
        alphas: `{model: alpha}`; `None` for models without regularisation.
        X_train: Training features.
        X_test: Test features.
        y_train: Training target.
        y_test: Test target.
        groups: Feature groups.

    Returns:
        `{model: result}` in `MODELS` order.
    """
    results: dict[str, RegressionResult] = {}
    for model in (m for m in MODELS if m in alphas):
        pipeline = build_regression_pipeline(model, groups, alphas[model])
        started = time.perf_counter()
        pipeline.fit(X_train, y_train)
        elapsed = time.perf_counter() - started
        test_pred = pipeline.predict(X_test)
        metrics = evaluate_regression(y_test.to_numpy(), test_pred)
        metrics.update(
            {
                "train_r2": evaluate_regression(
                    y_train.to_numpy(), pipeline.predict(X_train)
                )["r2"],
                "n_nonzero": float(np.count_nonzero(_linear_model(pipeline).coef_)),
                "fit_seconds": float(elapsed),
            }
        )
        logger.info(
            "  %-10s R2=%.4f RMSE=%.1f MAE=%.1f",
            model,
            metrics["r2"],
            metrics["rmse"],
            metrics["mae"],
        )
        results[model] = RegressionResult(
            model, alphas[model], metrics, pipeline, test_pred
        )
    return results


def results_table(results: dict[str, RegressionResult]) -> pd.DataFrame:
    """Return one row per model, columns `RESULT_COLUMNS`, in `MODELS` order."""
    rows = [
        {
            "model": result.model,
            "log_target": result.model in LOG_TARGET_MODELS,
            "alpha": result.alpha,
            **{c: result.metrics[c] for c in RESULT_COLUMNS[3:]},
        }
        for result in results.values()
    ]
    return pd.DataFrame(rows, columns=list(RESULT_COLUMNS))


def coefficient_table(result: RegressionResult) -> pd.DataFrame:
    """Coefficients of a fitted linear regression pipeline.

    For a log-target model `percent_change` is the change in annuity, in
    percent, per one standard deviation of a standardised column, or for a
    0/1 column between 1 and 0. For the raw-target model the coefficient is
    already in currency and `percent_change` is NaN. One-hot levels keep every
    level next to the intercept, so a single level's coefficient is not
    identified: only differences between levels of the same column are.

    Args:
        result: A fitted model from `fit_and_evaluate`.

    Returns:
        Columns `model, feature, coefficient, percent_change`; the intercept
        first, then the columns by absolute coefficient, largest first.
    """
    linear = _linear_model(result.pipeline)
    columns = pd.DataFrame(
        {
            "feature": result.pipeline[:-1].get_feature_names_out(),
            "coefficient": linear.coef_,
        }
    )
    columns = columns.reindex(
        columns["coefficient"].abs().sort_values(ascending=False).index
    )
    intercept = pd.DataFrame(
        {"feature": ["intercept"], "coefficient": [float(linear.intercept_)]}
    )
    table = pd.concat([intercept, columns], ignore_index=True)
    table.insert(0, "model", result.model)
    if result.model in LOG_TARGET_MODELS:
        table["percent_change"] = 100 * np.expm1(table["coefficient"])
    else:
        table["percent_change"] = np.nan
    return table


def ridge_path(
    X: pd.DataFrame,
    y: pd.Series,
    groups: FeatureGroups,
    alphas: tuple[float, ...],
) -> pd.DataFrame:
    """Fit Ridge once per alpha and record every coefficient.

    Shows how the penalty shrinks the coefficients and splits weight between
    correlated columns.

    Args:
        X: Training features.
        y: Training target.
        groups: Feature groups.
        alphas: Penalty strengths, in the order to report.

    Returns:
        Columns `alpha, feature, coefficient`, one row per alpha and feature.
    """
    parts = []
    for alpha in alphas:
        pipeline = build_regression_pipeline("ridge", groups, alpha).fit(X, y)
        parts.append(
            pd.DataFrame(
                {
                    "alpha": float(alpha),
                    "feature": pipeline[:-1].get_feature_names_out(),
                    "coefficient": _linear_model(pipeline).coef_,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def cli() -> None:
    """Entry point for `uv run cs-regress`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Regression track on AMT_ANNUITY.")
    parser.add_argument("--no-track", action="store_true")
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args()
    report_dir: Path = args.report_dir
    figures = report_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    loader = DataLoader.from_settings(get_training_settings())
    X_train, X_test, y_train, y_test = regression_split(
        loader.load(), test_size=loader.test_size
    )
    groups = regression_groups(X_train)
    logger.info("Regression on %d training rows.", len(X_train))

    X_search = X_train.sample(frac=SEARCH_FRACTION, random_state=RANDOM_STATE)
    y_search = y_train.loc[X_search.index]
    searches: dict[str, AlphaSearch] = {}
    for model, alphas in ALPHA_GRIDS.items():
        logger.info("Searching alpha for %s on %d rows ...", model, len(X_search))
        search = tune_alpha(
            model, X_search, y_search, groups, alphas, cv=regression_folds(CV_SPLITS)
        )
        searches[model] = search
        if search.at_edge:
            logger.warning(
                "Best alpha for %s is %g, at the edge of the grid.",
                model,
                search.best_alpha,
            )

    alphas_by_model: dict[str, float | None] = {
        model: searches[model].best_alpha if model in searches else None
        for model in MODELS
    }
    results = fit_and_evaluate(
        alphas_by_model, X_train, X_test, y_train, y_test, groups
    )

    metrics_csv = report_dir / "regression_metrics.csv"
    table = results_table(results)
    table.to_csv(metrics_csv, index=False)
    coefficients_csv = report_dir / "regression_coefficients.csv"
    pd.concat(
        [coefficient_table(result) for result in results.values()], ignore_index=True
    ).to_csv(coefficients_csv, index=False)
    search_csv = report_dir / "regression_alpha_search.csv"
    pd.concat(
        [s.cv_results.assign(model=m) for m, s in searches.items()], ignore_index=True
    )[["model", "alpha", "cv_rmse", "cv_rmse_std"]].to_csv(search_csv, index=False)

    path_csv = report_dir / "regression_ridge_path.csv"
    ridge_path(X_search, y_search, groups, ALPHA_GRIDS["ridge"]).to_csv(
        path_csv, index=False
    )

    regularised = min(searches, key=lambda m: searches[m].cv_results["cv_rmse"].min())
    shown = ("linear_raw", "linear", regularised)
    artifacts = [
        metrics_csv,
        coefficients_csv,
        search_csv,
        path_csv,
        plot_residuals(
            y_test.to_numpy(),
            {m: results[m].test_pred for m in shown},
            figures / "regression_residuals.png",
        ),
        plot_param_curve(
            {m: s.cv_results for m, s in searches.items()},
            figures / "regression_alpha.png",
            param="alpha",
            metric="cv_rmse",
            label="CV RMSE",
            best={m: s.best_alpha for m, s in searches.items()},
        ),
    ]
    logger.info("Regression results:\n%s", table.to_string(index=False))

    if args.no_track:
        return
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(ML_OUTCOMES_EXPERIMENT_NAME)
    for model, result in results.items():
        with mlflow.start_run(run_name=f"regression__{model}"):
            mlflow.log_params(
                {
                    "model": model,
                    "target": REGRESSION_TARGET,
                    "log_target": model in LOG_TARGET_MODELS,
                    "alpha": result.alpha,
                    "features": ",".join(REGRESSION_FEATURES),
                    "transform": "boxcox",
                    "search_fraction": SEARCH_FRACTION,
                    "cv_splits": CV_SPLITS,
                }
            )
            mlflow.log_metrics(result.metrics)
    with mlflow.start_run(run_name="regression_summary"):
        for path in artifacts:
            mlflow.log_artifact(str(path))
