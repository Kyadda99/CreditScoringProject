"""Report figures: ROC/PR curves, importance bars, Optuna plots."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import pytest

import report_plots
from config import RANDOM_STATE
from report_plots import (
    param_importances,
    plot_fold_spread,
    plot_importance,
    plot_optuna,
    plot_param_curve,
    plot_residuals,
    plot_roc_pr,
)

PNG_SIGNATURE = b"\x89PNG"


def _is_png(path: Path) -> bool:
    return path.is_file() and path.read_bytes()[:4] == PNG_SIGNATURE


def _labels_and_scores() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    rng = np.random.default_rng(RANDOM_STATE)
    y = rng.integers(0, 2, 200)
    return y, {
        "good": np.clip(y * 0.6 + rng.random(200) * 0.4, 0, 1),
        "noise": rng.random(200),
    }


def test_plot_roc_pr_writes_a_png(tmp_path: Path) -> None:
    y, probas = _labels_and_scores()
    path = plot_roc_pr(
        y, probas, {"good": 0.5, "noise": 0.3}, tmp_path / "figs" / "curves.png"
    )
    assert path == tmp_path / "figs" / "curves.png"
    assert _is_png(path)


def test_plot_roc_pr_rejects_a_model_without_threshold(tmp_path: Path) -> None:
    y, probas = _labels_and_scores()
    with pytest.raises(ValueError, match="noise"):
        plot_roc_pr(y, probas, {"good": 0.5}, tmp_path / "curves.png")


def test_plot_importance_writes_a_png(tmp_path: Path) -> None:
    table = pd.DataFrame(
        {
            "feature": [f"f{i}" for i in range(30)],
            "importance_mean": np.linspace(0.05, 0.0, 30),
            "importance_std": np.full(30, 0.002),
        }
    )
    path = plot_importance(table, tmp_path / "importance.png", top=10)
    assert _is_png(path)


def _study(n_trials: int) -> optuna.Study:
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
    )
    study.optimize(
        lambda t: -((t.suggest_float("x", -1, 1) - 0.2) ** 2)
        + t.suggest_float("y", 0, 1) * 0.1,
        n_trials=n_trials,
    )
    return study


def test_plot_optuna_writes_history_and_importances(tmp_path: Path) -> None:
    paths = plot_optuna(_study(6), tmp_path, "demo")
    assert [p.name for p in paths] == [
        "demo_optimization_history.png",
        "demo_param_importances.png",
    ]
    assert all(_is_png(p) for p in paths)


def test_plot_optuna_rejects_a_study_without_completed_trials(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="completed"):
        plot_optuna(_study(0), tmp_path, "empty")
    with pytest.raises(ValueError, match="completed"):
        plot_optuna(_study(1), tmp_path, "single")


def _three_param_study() -> optuna.Study:
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.RandomSampler(seed=10)
    )
    study.optimize(
        lambda t: t.suggest_float("x", 0, 2) ** 2
        + t.suggest_float("y", -1, 1) ** 3
        - t.suggest_float("z", 0, 1.5) ** 4,
        n_trials=20,
    )
    return study


def test_param_importances_are_seeded() -> None:
    study = _three_param_study()
    assert param_importances(study) == param_importances(study)


def test_report_plots_does_not_import_matplotlib_at_module_level() -> None:
    tree = ast.parse(Path(report_plots.__file__).read_text(encoding="utf-8"))
    top_level = [
        alias.name
        for node in tree.body
        if isinstance(node, ast.Import | ast.ImportFrom)
        for alias in node.names
    ] + [node.module or "" for node in tree.body if isinstance(node, ast.ImportFrom)]
    assert not any(name.startswith("matplotlib") for name in top_level)


def _regression_predictions() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    rng = np.random.default_rng(RANDOM_STATE)
    y = rng.uniform(1_000, 50_000, 10)
    return y, {"linear": y * 1.1, "ridge": y * 0.9}


def test_plot_residuals_writes_a_png(tmp_path: Path) -> None:
    y, predictions = _regression_predictions()
    path = plot_residuals(y, predictions, tmp_path / "figs" / "residuals.png")
    assert path == tmp_path / "figs" / "residuals.png"
    assert _is_png(path)


def test_plot_residuals_samples_the_same_rows_for_every_model() -> None:
    y, predictions = _regression_predictions()
    fig = report_plots._residual_figure(y, predictions, sample=4)
    scatter_axes = fig.axes[0::2]
    assert len(scatter_axes) == 2
    offsets = [ax.collections[0].get_offsets() for ax in scatter_axes]
    assert [len(o) for o in offsets] == [4, 4]
    np.testing.assert_allclose(offsets[0][:, 0], offsets[1][:, 0])
    report_plots._pyplot().close(fig)


def test_plot_param_curve_writes_a_png(tmp_path: Path) -> None:
    search = pd.DataFrame(
        {"alpha": [0.1, 1.0, 10.0], "cv_rmse": [3.0, 2.0, 2.5], "cv_rmse_std": 0.1}
    )
    path = plot_param_curve(
        {"ridge": search, "lasso": search},
        tmp_path / "alpha.png",
        param="alpha",
        metric="cv_rmse",
        label="CV RMSE",
        best={"ridge": 1.0, "lasso": 1.0},
    )
    assert _is_png(path)


def _curve() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "max_depth": [2, 4, 8],
            "cv_pr_auc": [0.15, 0.2, 0.18],
            "cv_pr_auc_std": 0.01,
            "train_pr_auc": [0.16, 0.25, 0.4],
        }
    )


def test_plot_param_curve_draws_train_and_validation_lines() -> None:
    fig = report_plots._param_figure(
        {"random_forest": _curve()},
        param="max_depth",
        metric="cv_pr_auc",
        label="PR-AUC",
        best=None,
        log_x=False,
        train_metric="train_pr_auc",
    )
    ax = fig.axes[0]
    assert ax.get_xscale() == "linear"
    assert ax.get_xlabel() == "max_depth"
    assert ax.get_ylabel() == "PR-AUC"
    train = [line for line in ax.get_lines() if line.get_label() == "train"]
    assert len(train) == 1
    np.testing.assert_allclose(train[0].get_ydata(), [0.16, 0.25, 0.4])
    assert not [line for line in ax.get_lines() if line.get_label() == "chosen"]
    report_plots._pyplot().close(fig)


def test_plot_param_curve_marks_the_chosen_value_on_a_log_axis() -> None:
    fig = report_plots._param_figure(
        {"a": _curve(), "b": _curve()},
        param="max_depth",
        metric="cv_pr_auc",
        label="PR-AUC",
        best={"a": 4, "b": 8},
        log_x=True,
        train_metric=None,
    )
    assert len(fig.axes) == 2
    for ax, chosen in zip(fig.axes, (4, 8), strict=True):
        assert ax.get_xscale() == "log"
        lines = [line for line in ax.get_lines() if line.get_label() == "chosen"]
        assert lines[0].get_xdata()[0] == chosen
        assert not [line for line in ax.get_lines() if line.get_label() == "train"]
    report_plots._pyplot().close(fig)


def test_plot_fold_spread_writes_a_png(tmp_path: Path) -> None:
    rng = np.random.default_rng(RANDOM_STATE)
    rows = [
        {
            "dataset": dataset,
            "strategy": strategy,
            "seed": seed,
            "fold": fold,
            "n_rows": 100,
            "positive_rate": 0.08 + rng.normal(0, 0.01),
            "pr_auc": 0.2 + rng.normal(0, 0.02),
            "roc_auc": 0.75,
        }
        for dataset in ("full", "small")
        for strategy in ("kfold", "stratified")
        for seed in (42, 43)
        for fold in range(5)
    ]
    path = plot_fold_spread(pd.DataFrame(rows), tmp_path / "spread.png")
    assert _is_png(path)
