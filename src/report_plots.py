"""Report figures: curves, importances, Optuna plots, regression and CV checks.

Training-side only. matplotlib is imported inside each function, so importing
this module does not pull it in.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    precision_score,
    recall_score,
)

from config import RANDOM_STATE

if TYPE_CHECKING:
    import optuna
    from matplotlib.figure import Figure

DPI = 120


def _pyplot():  # noqa: ANN202
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _save(fig, path: Path) -> Path:  # noqa: ANN001
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    _pyplot().close(fig)
    return path


def plot_roc_pr(
    y_true: np.ndarray,
    probas: Mapping[str, np.ndarray],
    thresholds: Mapping[str, float],
    path: Path,
) -> Path:
    """Plot ROC and precision-recall curves for several models side by side.

    Each model's operating point (precision and recall at its own threshold)
    is marked on the precision-recall panel.

    Args:
        y_true: True 0/1 labels.
        probas: `{model name: default probabilities}`.
        thresholds: `{model name: decision threshold}`; one per model.
        path: PNG to write; parent directories are created.

    Returns:
        `path`.
    """
    missing = [name for name in probas if name not in thresholds]
    if missing:
        raise ValueError(f"no threshold for: {', '.join(missing)}")
    plt = _pyplot()
    fig, (roc_ax, pr_ax) = plt.subplots(1, 2, figsize=(13, 5.5))
    for index, (name, proba) in enumerate(probas.items()):
        color = f"C{index}"
        RocCurveDisplay.from_predictions(
            y_true, proba, name=name, ax=roc_ax, curve_kwargs={"color": color}
        )
        PrecisionRecallDisplay.from_predictions(
            y_true, proba, name=name, ax=pr_ax, curve_kwargs={"color": color}
        )
        predicted = (proba >= thresholds[name]).astype(int)
        pr_ax.plot(
            recall_score(y_true, predicted, zero_division=0),
            precision_score(y_true, predicted, zero_division=0),
            marker="o",
            markersize=8,
            markeredgecolor="black",
            color=color,
            linestyle="none",
        )
    roc_ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1)
    pr_ax.axhline(
        float(np.mean(y_true)),
        color="grey",
        linestyle="--",
        linewidth=1,
        label="base rate",
    )
    roc_ax.set_title("ROC")
    pr_ax.set_title("Precision-recall (dot: operating point)")
    for ax in (roc_ax, pr_ax):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="best")
    return _save(fig, path)


def plot_importance(table: pd.DataFrame, path: Path, top: int = 20) -> Path:
    """Plot the largest permutation importances as horizontal bars.

    Args:
        table: Columns `feature, importance_mean, importance_std`, sorted
            descending.
        path: PNG to write; parent directories are created.
        top: Number of rows shown.

    Returns:
        `path`.
    """
    rows = table.head(top).iloc[::-1]
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(rows) + 1.5))
    ax.barh(
        rows["feature"],
        rows["importance_mean"],
        xerr=rows["importance_std"],
        color="C0",
    )
    ax.set_xlabel("drop in PR-AUC when the column is permuted")
    ax.set_title(f"Permutation importance, top {len(rows)}")
    ax.grid(axis="x", alpha=0.3)
    return _save(fig, path)


def _importance_evaluator():  # noqa: ANN202
    from optuna.importance import FanovaImportanceEvaluator

    return FanovaImportanceEvaluator(seed=RANDOM_STATE)


def param_importances(study: optuna.Study) -> dict[str, float]:
    """Seeded fANOVA importance of each searched parameter, largest first.

    Args:
        study: Study with at least two completed trials.

    Returns:
        `{parameter: importance}`; the values sum to 1.
    """
    import optuna

    return dict(
        optuna.importance.get_param_importances(
            study, evaluator=_importance_evaluator()
        )
    )


def plot_optuna(study: optuna.Study, out_dir: Path, prefix: str) -> list[Path]:
    """Write a study's optimisation history and parameter importances.

    Args:
        study: Study with at least two completed trials.
        out_dir: Folder for the PNGs; created if missing.
        prefix: File name prefix.

    Returns:
        Paths of `{prefix}_optimization_history.png` and
        `{prefix}_param_importances.png`.
    """
    import optuna
    from optuna.visualization import matplotlib as optuna_plots

    completed = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    if len(completed) < 2:
        raise ValueError(
            f"study {study.study_name!r} has {len(completed)} completed trials;"
            " parameter importance needs at least 2"
        )
    _pyplot()
    paths = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        history = optuna_plots.plot_optimization_history(study)
        paths.append(
            _save(history.figure, out_dir / f"{prefix}_optimization_history.png")
        )
        importances = optuna_plots.plot_param_importances(
            study, evaluator=_importance_evaluator()
        )
        paths.append(
            _save(importances.figure, out_dir / f"{prefix}_param_importances.png")
        )
    return paths


def _residual_figure(
    y_true: np.ndarray, predictions: Mapping[str, np.ndarray], sample: int
) -> Figure:
    y_true = np.asarray(y_true, dtype=float)
    rng = np.random.default_rng(RANDOM_STATE)
    rows = np.sort(rng.choice(len(y_true), min(sample, len(y_true)), replace=False))
    actual = y_true[rows]
    plt = _pyplot()
    fig, axes = plt.subplots(
        len(predictions), 2, figsize=(11, 4 * len(predictions)), squeeze=False
    )
    for (name, predicted_all), (fit_ax, res_ax) in zip(
        predictions.items(), axes, strict=True
    ):
        predicted = np.asarray(predicted_all, dtype=float)[rows]
        fit_ax.scatter(actual, predicted, s=4, alpha=0.3)
        low = min(actual.min(), predicted.min())
        high = max(actual.max(), predicted.max())
        fit_ax.plot([low, high], [low, high], color="C3", lw=1)
        fit_ax.set_xscale("log")
        fit_ax.set_yscale("log")
        fit_ax.set_xlabel("actual")
        fit_ax.set_ylabel("predicted")
        fit_ax.set_title(f"{name}: predicted vs actual (line: y = x)")
        res_ax.scatter(predicted, actual - predicted, s=4, alpha=0.3)
        res_ax.axhline(0, color="C3", lw=1)
        res_ax.set_xscale("log")
        res_ax.xaxis.set_minor_formatter(plt.NullFormatter())
        res_ax.set_xlabel("predicted")
        res_ax.set_ylabel("residual (actual - predicted)")
        res_ax.set_title(f"{name}: residuals")
        for ax in (fit_ax, res_ax):
            ax.grid(alpha=0.3)
    return fig


def plot_residuals(
    y_true: np.ndarray,
    predictions: Mapping[str, np.ndarray],
    path: Path,
    sample: int = 5000,
) -> Path:
    """Plot predicted vs actual and residuals vs predicted, one row per model.

    Args:
        y_true: True values.
        predictions: `{model: predictions}` on the same rows.
        path: PNG to write; parent directories are created.
        sample: Most points drawn; the same seeded rows for every model.

    Returns:
        `path`.
    """
    return _save(_residual_figure(y_true, predictions, sample), path)


def _param_figure(
    curves: Mapping[str, pd.DataFrame],
    *,
    param: str,
    metric: str,
    label: str,
    best: Mapping[str, float] | None,
    log_x: bool,
    train_metric: str | None,
) -> Figure:
    plt = _pyplot()
    fig, axes = plt.subplots(1, len(curves), figsize=(5.5 * len(curves), 4))
    for ax, (name, table) in zip(np.atleast_1d(axes), curves.items(), strict=True):
        ax.errorbar(
            table[param],
            table[metric],
            yerr=table[f"{metric}_std"],
            marker="o",
            label="validation",
        )
        if train_metric is not None:
            ax.plot(table[param], table[train_metric], "--", marker=".", label="train")
        if best is not None:
            ax.axvline(best[name], color="C3", ls="--", lw=1, label="chosen")
        if log_x:
            ax.set_xscale("log")
        ax.set_xlabel(param)
        ax.set_ylabel(label)
        ax.set_title(name)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    return fig


def plot_param_curve(
    curves: Mapping[str, pd.DataFrame],
    path: Path,
    *,
    param: str,
    metric: str,
    label: str,
    best: Mapping[str, float] | None = None,
    log_x: bool = True,
    train_metric: str | None = None,
) -> Path:
    """Plot a cross-validated score against one hyperparameter, one panel each.

    Args:
        curves: `{panel title: table}`; each table has the columns `param`,
            `metric`, `f"{metric}_std"` and, when given, `train_metric`.
        path: PNG to write; parent directories are created.
        param: Column on the x axis, also its label.
        metric: Cross-validated score, drawn with its standard deviation.
        label: Y axis label.
        best: `{panel title: chosen value}`, marked on each panel.
        log_x: Logarithmic x axis.
        train_metric: Training score column, drawn dashed; the gap to the
            validation score shows overfitting.

    Returns:
        `path`.
    """
    fig = _param_figure(
        curves,
        param=param,
        metric=metric,
        label=label,
        best=best,
        log_x=log_x,
        train_metric=train_metric,
    )
    return _save(fig, path)


def plot_fold_spread(folds: pd.DataFrame, path: Path) -> Path:
    """Plot per-fold default rate and PR-AUC for each dataset and CV strategy.

    Args:
        folds: Columns `dataset, strategy, positive_rate, pr_auc`, one row per
            fold.
        path: PNG to write; parent directories are created.

    Returns:
        `path`.
    """
    keys = list(folds.groupby(["dataset", "strategy"], sort=True).groups)
    labels = [f"{dataset}\n{strategy}" for dataset, strategy in keys]
    rng = np.random.default_rng(RANDOM_STATE)
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, column, title in (
        (axes[0], "positive_rate", "Default rate in the test fold"),
        (axes[1], "pr_auc", "PR-AUC on the test fold"),
    ):
        values = [
            folds.loc[
                (folds["dataset"] == d) & (folds["strategy"] == s), column
            ].to_numpy()
            for d, s in keys
        ]
        ax.boxplot(values, showfliers=False)
        for position, points in enumerate(values, start=1):
            jitter = rng.uniform(-0.12, 0.12, len(points))
            ax.scatter(position + jitter, points, s=8, alpha=0.6)
        ax.set_xticks(range(1, len(keys) + 1), labels)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    return _save(fig, path)
