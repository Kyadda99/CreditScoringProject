"""Regression track: leak-free data, log-target pipelines, metrics."""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GridSearchCV

import regression
from config import ENGINEERED_FEATURES, ID_COLUMN, TARGET, FeatureGroups
from conftest import mlflow_experiment
from regression import (
    MODELS,
    REGRESSION_FEATURES,
    REGRESSION_TARGET,
    RegressionResult,
    build_regression_pipeline,
    coefficient_table,
    fit_and_evaluate,
    regression_folds,
    regression_groups,
    regression_split,
    results_table,
    ridge_path,
    tune_alpha,
)
from test_characterisation import synthetic_frame

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ROWS = 300
LEAKY = ("AMT_ANNUITY", "ANNUITY_INCOME_RATIO", "CREDIT_TERM", "TARGET")


def regression_frame(rows: int = ROWS, seed: int = 5) -> pd.DataFrame:
    """Synthetic raw frame whose annuity follows the credit amount."""
    frame, target = synthetic_frame(rows=rows, seed=seed)
    rng = np.random.default_rng(seed)
    frame[REGRESSION_TARGET] = (
        0.05 * frame["AMT_CREDIT"] * rng.uniform(0.9, 1.1, size=rows)
    )
    frame[TARGET] = target
    frame[ID_COLUMN] = np.arange(rows)
    return frame


@pytest.fixture(scope="module")
def split() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return regression_split(regression_frame())


@pytest.fixture(scope="module")
def groups(split: tuple[pd.DataFrame, ...]) -> FeatureGroups:
    return regression_groups(split[0])


def test_regression_features_drop_exactly_the_target_derived_ones() -> None:
    assert set(ENGINEERED_FEATURES) - set(REGRESSION_FEATURES) == {
        "ANNUITY_INCOME_RATIO",
        "CREDIT_TERM",
    }


def test_regression_split_drops_missing_and_non_positive_targets() -> None:
    frame = regression_frame()
    frame.loc[[0, 1, 2], REGRESSION_TARGET] = [np.nan, 0.0, -5.0]
    X_train, X_test, y_train, y_test = regression_split(frame)
    kept = set(X_train.index) | set(X_test.index)
    assert not kept & {0, 1, 2}
    assert len(X_train) + len(X_test) == ROWS - 3
    assert (y_train > 0).all() and (y_test > 0).all()


def test_regression_split_removes_target_default_label_and_id_from_x(
    split: tuple[pd.DataFrame, ...],
) -> None:
    for frame in split[:2]:
        assert not {REGRESSION_TARGET, TARGET, ID_COLUMN} & set(frame.columns)


@pytest.mark.parametrize("model", MODELS)
def test_regression_pipeline_sees_no_target_or_target_derived_column(
    model: str, split: tuple[pd.DataFrame, ...], groups: FeatureGroups
) -> None:
    X_train, _, y_train, _ = split
    pipeline = build_regression_pipeline(model, groups).fit(X_train, y_train)
    names = pipeline[:-1].get_feature_names_out()
    assert not [n for n in names if any(leak in n for leak in LEAKY)]


def test_log_models_predict_in_currency(
    split: tuple[pd.DataFrame, ...], groups: FeatureGroups
) -> None:
    X_train, X_test, y_train, _ = split
    pipeline = build_regression_pipeline("linear", groups).fit(X_train, y_train)
    predicted = pipeline.predict(X_test)
    assert (predicted > 0).all()
    ratio = np.median(predicted) / np.median(y_train)
    assert 0.5 < ratio < 2.0


@pytest.mark.parametrize("model", MODELS)
def test_numeric_columns_are_power_transformed_before_scaling(
    model: str, groups: FeatureGroups
) -> None:
    """Heavy tails scaled linearly reach the log target, and exp() explodes."""
    pipeline = build_regression_pipeline(model, groups)
    numeric = dict(
        (name, steps)
        for name, steps, _ in pipeline.named_steps["preprocessor"].transformers
    )["numeric"]
    assert [name for name, _ in numeric.steps][0] == "power"


def test_unknown_model_raises(groups: FeatureGroups) -> None:
    with pytest.raises(ValueError, match="linear_raw"):
        build_regression_pipeline("svr", groups)


@pytest.fixture(scope="module")
def results(
    split: tuple[pd.DataFrame, ...], groups: FeatureGroups
) -> dict[str, RegressionResult]:
    return fit_and_evaluate(
        {"linear_raw": None, "linear": None, "lasso": 1.0}, *split, groups
    )


def test_tune_alpha_returns_one_row_per_alpha_and_the_best(
    split: tuple[pd.DataFrame, ...], groups: FeatureGroups
) -> None:
    X_train, _, y_train, _ = split
    search = tune_alpha(
        "ridge", X_train, y_train, groups, (0.1, 1.0, 10.0), cv=regression_folds(3)
    )
    assert list(search.cv_results["alpha"]) == [0.1, 1.0, 10.0]
    best_row = search.cv_results.loc[search.cv_results["cv_rmse"].idxmin()]
    assert search.best_alpha == best_row["alpha"]
    assert search.model == "ridge"


def test_alpha_at_grid_edge_is_flagged(
    split: tuple[pd.DataFrame, ...], groups: FeatureGroups
) -> None:
    X_train, _, y_train, _ = split
    search = tune_alpha(
        "ridge", X_train, y_train, groups, (1e6, 1e7), cv=regression_folds(3)
    )
    assert search.best_alpha == 1e6
    assert search.at_edge is True


def test_alpha_inside_the_grid_is_not_flagged(
    split: tuple[pd.DataFrame, ...],
    groups: FeatureGroups,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_fit(self: GridSearchCV, X: object, y: object) -> GridSearchCV:
        self.cv_results_ = {
            "param_model__regressor__alpha": np.array([0.1, 1.0, 10.0]),
            "mean_test_score": np.array([-3.0, -1.0, -2.0]),
            "std_test_score": np.array([0.1, 0.1, 0.1]),
        }
        self.best_params_ = {"model__regressor__alpha": 1.0}
        return self

    monkeypatch.setattr(GridSearchCV, "fit", fake_fit)
    X_train, _, y_train, _ = split
    search = tune_alpha("ridge", X_train, y_train, groups, (0.1, 1.0, 10.0))
    assert search.best_alpha == 1.0
    assert search.at_edge is False
    assert list(search.cv_results["cv_rmse"]) == [3.0, 1.0, 2.0]


def test_lasso_with_large_alpha_zeroes_coefficients(
    results: dict[str, RegressionResult],
) -> None:
    assert (
        results["lasso"].metrics["n_nonzero"] < results["linear"].metrics["n_nonzero"]
    )


def test_fit_and_evaluate_reports_test_and_train_metrics(
    results: dict[str, RegressionResult], split: tuple[pd.DataFrame, ...]
) -> None:
    linear = results["linear"]
    assert {"r2", "rmse", "mae", "train_r2", "n_nonzero", "fit_seconds"} <= set(
        linear.metrics
    )
    assert len(linear.test_pred) == len(split[1])
    assert linear.alpha is None
    assert results["lasso"].alpha == 1.0


def test_results_table_columns_and_order(
    results: dict[str, RegressionResult],
) -> None:
    table = results_table(results)
    assert list(table.columns) == [
        "model",
        "log_target",
        "alpha",
        "r2",
        "rmse",
        "mae",
        "train_r2",
        "n_nonzero",
        "fit_seconds",
    ]
    assert list(table["model"]) == ["linear_raw", "linear", "lasso"]
    assert list(table["log_target"]) == [False, True, True]


def test_coefficient_table_intercept_first_and_percent_change(
    results: dict[str, RegressionResult],
) -> None:
    linear = coefficient_table(results["linear"])
    assert list(linear.columns) == [
        "model",
        "feature",
        "coefficient",
        "percent_change",
    ]
    assert linear.loc[0, "feature"] == "intercept"
    assert linear["percent_change"].to_numpy() == pytest.approx(
        100 * np.expm1(linear["coefficient"].to_numpy())
    )
    rest = linear["coefficient"].iloc[1:].abs().to_numpy()
    assert (np.diff(rest) <= 0).all()
    assert coefficient_table(results["linear_raw"])["percent_change"].isna().all()


REPORTS = (
    "regression_metrics.csv",
    "regression_ridge_path.csv",
    "regression_coefficients.csv",
    "regression_alpha_search.csv",
    "figures/regression_residuals.png",
    "figures/regression_alpha.png",
)


class _FakeLoader:
    test_size = 0.2

    def load(self) -> pd.DataFrame:
        return regression_frame()


def test_ridge_path_shrinks_coefficients_as_alpha_grows(
    split: tuple[pd.DataFrame, ...], groups: FeatureGroups
) -> None:
    X_train, _, y_train, _ = split
    path = ridge_path(X_train, y_train, groups, (0.1, 10.0, 1e4))
    assert list(path.columns) == ["alpha", "feature", "coefficient"]
    names = list(
        build_regression_pipeline("ridge", groups)[:-1]
        .fit(X_train, y_train)
        .get_feature_names_out()
    )
    for alpha in (0.1, 10.0, 1e4):
        assert list(path.loc[path["alpha"] == alpha, "feature"]) == names
    norms = path.groupby("alpha")["coefficient"].apply(lambda c: np.linalg.norm(c))
    assert list(norms.index) == [0.1, 10.0, 1e4]
    assert (np.diff(norms.to_numpy()) < 0).all()


@pytest.fixture(scope="module")
def fitted_models(
    split: tuple[pd.DataFrame, ...], groups: FeatureGroups
) -> dict[str, RegressionResult]:
    return fit_and_evaluate(
        {"linear_raw": None, "linear": None, "ridge": 1.0, "lasso": 1e-3},
        *split,
        groups,
    )


@pytest.fixture
def small_cli(
    monkeypatch: pytest.MonkeyPatch, fitted_models: dict[str, RegressionResult]
) -> dict[str, list]:
    """Run the CLI on the synthetic frame with the fitting faked."""
    calls: dict[str, list] = {"search_rows": [], "path_rows": [], "alphas": []}

    def fake_tune(
        model: str,
        X: pd.DataFrame,
        y: pd.Series,
        groups: FeatureGroups,
        alphas: tuple[float, ...],
        cv: object = None,
    ) -> regression.AlphaSearch:
        calls["search_rows"].append(len(X))
        best = alphas[len(alphas) // 2] if len(alphas) > 2 else alphas[0]
        table = pd.DataFrame({"alpha": alphas, "cv_rmse": 1.0, "cv_rmse_std": 0.1})
        return regression.AlphaSearch(
            model, best, best in (min(alphas), max(alphas)), table
        )

    def fake_fit(
        alphas: dict[str, float | None], *args: object
    ) -> dict[str, RegressionResult]:
        calls["alphas"].append(alphas)
        return {m: fitted_models[m] for m in alphas}

    def fake_path(
        X: pd.DataFrame, y: pd.Series, groups: FeatureGroups, alphas: tuple
    ) -> pd.DataFrame:
        calls["path_rows"].append(len(X))
        return pd.DataFrame({"alpha": [1.0], "feature": ["f"], "coefficient": [0.1]})

    monkeypatch.setattr(regression.DataLoader, "from_settings", lambda _: _FakeLoader())
    monkeypatch.setattr(regression, "tune_alpha", fake_tune)
    monkeypatch.setattr(regression, "fit_and_evaluate", fake_fit)
    monkeypatch.setattr(regression, "ridge_path", fake_path)
    monkeypatch.setattr(
        regression, "ALPHA_GRIDS", {"ridge": (0.1, 1.0, 10.0), "lasso": (1e-4, 1e-3)}
    )
    return calls


def test_cli_searches_on_a_subsample_and_fits_the_chosen_alphas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, small_cli: dict[str, list]
) -> None:
    monkeypatch.setattr(regression, "SEARCH_FRACTION", 0.5)
    monkeypatch.setattr(
        "sys.argv", ["cs-regress", "--no-track", "--report-dir", str(tmp_path)]
    )
    regression.cli()
    half = round(ROWS * 0.8) // 2
    assert small_cli["search_rows"] == [half, half]
    assert small_cli["path_rows"] == [half]
    assert small_cli["alphas"] == [
        {"linear_raw": None, "linear": None, "ridge": 1.0, "lasso": 1e-4}
    ]


def test_cli_writes_every_report_and_logs_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mlflow_backend: str,
    small_cli: dict[str, list],
) -> None:
    import mlflow

    monkeypatch.setattr(regression, "MLFLOW_TRACKING_URI", mlflow_backend)
    experiment = mlflow_experiment(
        regression.ML_OUTCOMES_EXPERIMENT_NAME, tmp_path / "artifacts"
    )
    reports = tmp_path / "reports"
    monkeypatch.setattr("sys.argv", ["cs-regress", "--report-dir", str(reports)])
    regression.cli()
    for name in REPORTS:
        assert (reports / name).is_file(), name
    assert len(pd.read_csv(reports / "regression_metrics.csv")) == len(MODELS)
    runs = mlflow.search_runs([experiment])
    assert sorted(runs["tags.mlflow.runName"]) == sorted(
        [f"regression__{m}" for m in MODELS] + ["regression_summary"]
    )
    ridge = runs[runs["tags.mlflow.runName"] == "regression__ridge"].iloc[0]
    assert ridge["params.transform"] == "boxcox"
    assert ridge["params.search_fraction"] == str(regression.SEARCH_FRACTION)
    assert ridge["params.cv_splits"] == str(regression.CV_SPLITS)


@pytest.mark.usefixtures("small_cli")
def test_cli_no_track_logs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mlflow_backend: str
) -> None:
    import mlflow

    monkeypatch.setattr(regression, "MLFLOW_TRACKING_URI", mlflow_backend)
    reports = tmp_path / "reports"
    monkeypatch.setattr(
        "sys.argv", ["cs-regress", "--no-track", "--report-dir", str(reports)]
    )
    regression.cli()
    assert (reports / "regression_metrics.csv").is_file()
    assert mlflow.get_experiment_by_name(regression.ML_OUTCOMES_EXPERIMENT_NAME) is None


@pytest.mark.usefixtures("small_cli")
def test_cli_warns_when_the_best_alpha_is_at_the_grid_edge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(
        "sys.argv", ["cs-regress", "--no-track", "--report-dir", str(tmp_path)]
    )
    regression.cli()
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("lasso" in m and "edge" in m for m in warnings)
    assert not any("ridge" in m for m in warnings)


def test_cs_regress_script_is_registered() -> None:
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text("utf-8"))
    assert pyproject["project"]["scripts"]["cs-regress"] == "regression:cli"
