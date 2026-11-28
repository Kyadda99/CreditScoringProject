"""Prefect flows for the neural networks.

Prefect owns execution order and retries; MLflow records each model's run.
The training logic lives in the `*_training` modules, so it is testable
without the orchestration.

Usage:
    uv run cs-train-text
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import torch
from prefect import flow, task
from prefect.cache_policies import NO_CACHE

from config import (
    DESCRIPTIONS_PATH,
    MLFLOW_TRACKING_URI,
    NN_REPORT_DIR,
    TEXT_MODEL_PATH,
)
from nn.text_data import MIN_CLASS_COUNT, load_descriptions, split_frame
from nn.text_training import (
    BASELINE_RUN_NAME,
    LSTM_RUN_NAME,
    MAX_EPOCHS,
    TEXT_EXPERIMENT_NAME,
    label_classes,
    run_baseline,
    train_lstm,
)

logger = logging.getLogger(__name__)


@task(retries=2, retry_delay_seconds=10)
def load_text_task(path: Path, min_class_count: int) -> pd.DataFrame:
    """Load and clean the descriptions; retries because the read can fail."""
    return load_descriptions(path, min_class_count=min_class_count)


@task
def split_text_task(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split 70/15/15, stratified on the label."""
    return split_frame(frame)


@task(cache_policy=NO_CACHE)
def baseline_task(
    splits: dict[str, pd.DataFrame],
    classes: list[str],
    report_dir: Path,
    track: bool,
) -> dict[str, Any]:
    """Fit and score the TF-IDF baseline."""
    return run_baseline(splits, classes, report_dir=report_dir, track=track)


@task(cache_policy=NO_CACHE)
def lstm_task(
    splits: dict[str, pd.DataFrame],
    classes: list[str],
    output: Path,
    report_dir: Path,
    epochs: int,
    track: bool,
    device: str | None,
) -> dict[str, Any]:
    """Train and score the LSTM, then write its bundle to `output`."""
    return train_lstm(
        splits,
        classes,
        output=output,
        report_dir=report_dir,
        track=track,
        epochs=epochs,
        device=torch.device(device) if device is not None else None,
    )


@flow(name="text_training")
def text_training_flow(
    data_path: Path = DESCRIPTIONS_PATH,
    output: Path = TEXT_MODEL_PATH,
    report_dir: Path = NN_REPORT_DIR,
    epochs: int = MAX_EPOCHS,
    min_class_count: int = MIN_CLASS_COUNT,
    track: bool = True,
    device: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Train the baseline and the LSTM on one split and compare them on test.

    Args:
        data_path: Descriptions CSV from `cs-nn-download-text`.
        output: Where the LSTM bundle is written.
        report_dir: Where plots and per-class reports are written.
        epochs: Upper bound on LSTM epochs.
        min_class_count: Smaller purpose classes are merged into `other`.
        track: Record both runs in the MLflow experiment `nn-text`.
        device: Torch device name for the LSTM; the best available when `None`.

    Returns:
        `{"baseline": ..., "lstm": ...}` with each model's run id and metrics.
    """
    if track:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(TEXT_EXPERIMENT_NAME)

    report_dir.mkdir(parents=True, exist_ok=True)
    frame = load_text_task(data_path, min_class_count)
    splits = split_text_task(frame)
    classes = label_classes(splits["train"])

    baseline = baseline_task(splits, classes, report_dir, track)
    lstm = lstm_task(splits, classes, output, report_dir, epochs, track, device)

    table = pd.DataFrame(
        {
            name: {
                "test_accuracy": result["metrics"]["test_accuracy"],
                "test_macro_f1": result["metrics"]["test_macro_f1"],
                "run_id": result["run_id"],
            }
            for name, result in ((BASELINE_RUN_NAME, baseline), (LSTM_RUN_NAME, lstm))
        }
    ).T
    logger.info("Test-set comparison:\n%s", table.to_string())
    return {"baseline": baseline, "lstm": lstm}


def build_text_parser() -> argparse.ArgumentParser:
    """CLI for `cs-train-text`."""
    parser = argparse.ArgumentParser(
        description="Train the loan-purpose LSTM and its TF-IDF baseline."
    )
    parser.add_argument("--data", type=Path, default=DESCRIPTIONS_PATH)
    parser.add_argument("--output", type=Path, default=TEXT_MODEL_PATH)
    parser.add_argument(
        "--epochs",
        type=int,
        default=MAX_EPOCHS,
        help="Upper bound; early stopping usually ends sooner.",
    )
    parser.add_argument(
        "--track",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Record the runs in MLflow; --no-track skips it.",
    )
    return parser


def text_main() -> None:
    """Entry point for `uv run cs-train-text`."""
    # force=True: importing Prefect first leaves its handler on the root logger
    # at WARNING, and a plain basicConfig would then do nothing.
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(message)s", force=True
    )
    args = build_text_parser().parse_args()
    text_training_flow(
        data_path=args.data,
        output=args.output,
        epochs=args.epochs,
        track=args.track,
    )


if __name__ == "__main__":
    text_main()
