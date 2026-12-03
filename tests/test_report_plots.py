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
    plot_importance,
    plot_optuna,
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
