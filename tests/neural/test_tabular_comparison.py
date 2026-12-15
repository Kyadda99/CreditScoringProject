"""MLP size comparison and protocol rows on a small synthetic frame."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

import nn.tabular_comparison as tabular_comparison
from comparison import METRIC_COLUMNS, ComparisonProtocol
from data_loader import DataLoader
from neural.test_tabular_data import tabular_frame
from nn.tabular_comparison import (
    MLP_NOTE,
    compare_sizes,
    mlp_comparison_table,
    score_protocol,
)
from nn.tabular_data import make_splits

CPU = torch.device("cpu")
SIZES = {"small": (4,), "large": (16, 8)}


def test_compare_sizes_writes_curves_and_table(tmp_path: Path) -> None:
    splits = make_splits("binary", tabular_frame(), test_size=0.25)
    results = compare_sizes(
        splits, report_dir=tmp_path, track=False, epochs=2, device=CPU, sizes=SIZES
    )
    assert set(results) == {"small", "large"}
    table = pd.read_csv(tmp_path / "mlp_sizes.csv")
    small, large = table.set_index("size").loc[["small", "large"], "parameters"]
    assert small < large
    assert {"test_roc_auc", "test_pr_auc", "best_epoch", "epochs_run"} <= set(
        table.columns
    )
    assert (tmp_path / "mlp_size_curves.png").is_file()


def test_protocol_rows_have_every_metric_column() -> None:
    X_train, X_test, y_train, y_test = DataLoader().split(tabular_frame())
    rows = score_protocol(
        X_train,
        y_train,
        X_test,
        y_test,
        sizes={"small": (4,)},
        protocol=ComparisonProtocol(cv_splits=2),
        track=False,
        device="cpu",
        epochs=2,
    )
    assert set(METRIC_COLUMNS) <= set(rows["small"])
    assert rows["small"]["n_columns"] == X_train.shape[1]


def test_table_puts_mlp_next_to_classical_rows() -> None:
    classical = pd.DataFrame(
        [
            {"variant": "xgboost__median__onehot", "model": "xgboost"}
            | {c: 0.3 for c in METRIC_COLUMNS},
            {"variant": "lr__median__onehot", "model": "logistic_regression"}
            | {c: 0.1 for c in METRIC_COLUMNS},
        ]
    )
    mlp = {"small": {c: 0.2 for c in METRIC_COLUMNS}}
    mlp["large"] = {c: 0.25 for c in METRIC_COLUMNS}
    table = mlp_comparison_table(mlp, classical)
    assert list(table["variant"]) == [
        "xgboost__median__onehot",
        "mlp__large",
        "mlp__small",
        "lr__median__onehot",
    ]
    is_mlp = table["model"] == "tabular_mlp"
    assert (table.loc[is_mlp, "note"] == MLP_NOTE).all()
    assert table.loc[~is_mlp, "note"].isna().all()
    assert table.loc[table["variant"] == "lr__median__onehot", "pr_auc"].item() == 0.1


def test_cli_fails_before_training_without_final_table(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def never(*args: object, **kwargs: object) -> None:
        raise AssertionError("trained without a final table")

    monkeypatch.setattr(tabular_comparison, "compare_sizes", never)
    monkeypatch.setattr(tabular_comparison, "score_protocol", never)
    monkeypatch.setattr(tabular_comparison, "load_data", never)
    monkeypatch.setattr(
        sys,
        "argv",
        ["cs-compare-mlp", "--final-table", str(tmp_path / "missing.csv")],
    )
    with pytest.raises(SystemExit):
        tabular_comparison.cli()
    assert "cs-final-compare" in capsys.readouterr().err
