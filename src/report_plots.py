"""Report figures for the model comparison: curves, importances, Optuna plots.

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
