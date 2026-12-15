"""The binary MLP at two sizes, and next to the classical models.

`cs-compare-mlp --stage sizes` trains a small and a large binary MLP on the
same rows and overlays their learning curves. `--stage protocol` scores both
sizes with the comparison protocol the classical models went through (same
split, same folds, out-of-fold threshold) and writes them next to the rows of
`final_comparison.csv`, which `cs-final-compare` wrote from that split.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping
from pathlib import Path

import mlflow
import pandas as pd
import torch
from sklearn.pipeline import Pipeline

from comparison import DEFAULT_PROTOCOL, METRIC_COLUMNS, ComparisonProtocol
from config import DATA_PATH, MLFLOW_TRACKING_URI, NN_REPORT_DIR, REPORT_DIR
from data import load_data
from data_loader import DataLoader
from nn.tabular_data import TabularSplits, make_splits
from nn.tabular_estimator import TabularMLPClassifier
from nn.tabular_training import (
    HIDDEN_SIZES,
    MAX_EPOCHS,
    TABULAR_EXPERIMENT_NAME,
    MLPResult,
    train_mlp,
)
from nn.training import plot_history_overlay
from settings import get_training_settings
from trainer import threaded

logger = logging.getLogger(__name__)

# The large size overfits after epoch 6; a quarter of its width per layer
# tests whether less capacity helps.
MLP_SIZES: dict[str, tuple[int, ...]] = {"small": (64, 32), "large": HIDDEN_SIZES}
MLP_NOTE = "n_columns = raw input columns; the network's input width is larger"
MLP_MODEL = "tabular_mlp"
STAGES = ("sizes", "protocol", "all")
SIZE_TABLE = "mlp_sizes.csv"
SIZE_CURVES = "mlp_size_curves.png"
FINAL_TABLE: Path = REPORT_DIR / "final_comparison.csv"
OUTPUT: Path = REPORT_DIR / "mlp_comparison.csv"


def compare_sizes(
    splits: TabularSplits,
    *,
    report_dir: Path,
    track: bool,
    epochs: int,
    device: torch.device | None,
    sizes: Mapping[str, tuple[int, ...]] = MLP_SIZES,
) -> dict[str, MLPResult]:
    """Train one binary MLP per size on the same rows; write a table and curves.

    Returns:
        `{size name: result}`; runs are named `mlp_binary_{size}`.
    """
    results = {
        name: train_mlp(
            splits,
            report_dir=report_dir,
            track=track,
            hidden_sizes=hidden,
            epochs=epochs,
            device=device,
            run_name=f"mlp_binary_{name}",
        )
        for name, hidden in sizes.items()
    }
    table = pd.DataFrame(
        [
            {
                "size": name,
                "hidden_sizes": str(list(sizes[name])),
                "parameters": result.n_parameters,
                "best_epoch": result.best_epoch,
                "epochs_run": result.epochs_run,
                "best_val_loss": result.metrics["best_val_loss"],
                "test_roc_auc": result.metrics["test_roc_auc"],
                "test_pr_auc": result.metrics["test_pr_auc"],
            }
            for name, result in results.items()
        ]
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(report_dir / SIZE_TABLE, index=False)
    plot_history_overlay(
        {name: result.history for name, result in results.items()},
        report_dir / SIZE_CURVES,
        best_epochs={name: result.best_epoch for name, result in results.items()},
    )
    logger.info("MLP sizes:\n%s", table.to_string(index=False))
    return results


def score_protocol(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    sizes: Mapping[str, tuple[int, ...]] = MLP_SIZES,
    protocol: ComparisonProtocol = DEFAULT_PROTOCOL,
    track: bool,
    device: str | None,
    epochs: int = MAX_EPOCHS,
) -> dict[str, dict[str, float]]:
    """Score each size with the comparison protocol, on raw columns.

    Returns:
        `{size name: protocol metrics}`; runs are named `mlp_protocol_{size}`.
    """
    rows: dict[str, dict[str, float]] = {}
    for name, hidden in sizes.items():
        logger.info("Scoring the %s MLP under the protocol ...", name)
        pipeline = Pipeline(
            [
                (
                    "model",
                    TabularMLPClassifier(
                        hidden_sizes=hidden, epochs=epochs, device=device
                    ),
                )
            ]
        )
        with threaded():
            scored = protocol.fit_and_score(pipeline, X_train, y_train, X_test, y_test)
        rows[name] = scored.metrics
        if track:
            with mlflow.start_run(run_name=f"mlp_protocol_{name}"):
                mlflow.log_params(
                    {
                        "hidden_sizes": str(list(hidden)),
                        "cv_splits": protocol.cv_splits,
                        "max_epochs": epochs,
                    }
                )
                mlflow.log_metrics(scored.metrics)
    return rows


def mlp_comparison_table(
    mlp: Mapping[str, Mapping[str, float]], final_table: pd.DataFrame
) -> pd.DataFrame:
    """Put the MLP rows next to the classical ones, by out-of-fold PR-AUC."""
    classical = final_table[["variant", "model", *METRIC_COLUMNS]].assign(note=None)
    rows = pd.DataFrame(
        [
            {
                "variant": f"mlp__{name}",
                "model": MLP_MODEL,
                **{c: metrics.get(c) for c in METRIC_COLUMNS},
                "note": MLP_NOTE,
            }
            for name, metrics in mlp.items()
        ]
    )
    return (
        pd.concat([classical, rows], ignore_index=True)
        .sort_values("oof_pr_auc", ascending=False)
        .reset_index(drop=True)
    )


def build_parser() -> argparse.ArgumentParser:
    """CLI for `cs-compare-mlp`."""
    parser = argparse.ArgumentParser(
        description="Binary MLP: two sizes, and the comparison protocol."
    )
    parser.add_argument("--stage", choices=STAGES, default="all")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--final-table", type=Path, default=FINAL_TABLE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--report-dir", type=Path, default=NN_REPORT_DIR / "mlp_sizes")
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--device", default=None, help="e.g. cpu or cuda.")
    parser.add_argument(
        "--track",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Record the runs in MLflow; --no-track skips it.",
    )
    return parser


def cli() -> None:
    """Entry point for `uv run cs-compare-mlp`."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(message)s", force=True
    )
    parser = build_parser()
    args = parser.parse_args()
    if args.stage in ("protocol", "all") and not args.final_table.is_file():
        parser.error(
            f"{args.final_table} not found; run cs-final-compare first, so the"
            " MLP rows have classical rows from the same split next to them."
        )
    if args.track:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(TABULAR_EXPERIMENT_NAME)
    test_size = get_training_settings().test_size
    frame = load_data(args.data)
    if args.stage in ("sizes", "all"):
        compare_sizes(
            make_splits("binary", frame, test_size=test_size),
            report_dir=args.report_dir,
            track=args.track,
            epochs=args.epochs,
            device=torch.device(args.device) if args.device else None,
        )
    if args.stage in ("protocol", "all"):
        loader = DataLoader(path=args.data, test_size=test_size)
        X_train, X_test, y_train, y_test = loader.split(frame)
        rows = score_protocol(
            X_train,
            y_train,
            X_test,
            y_test,
            track=args.track,
            device=args.device,
            epochs=args.epochs,
        )
        table = mlp_comparison_table(rows, pd.read_csv(args.final_table))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.output, index=False)
        logger.info("MLP vs classical:\n%s", table.to_string(index=False))
