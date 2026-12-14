"""Prefect flows for the neural networks.

Prefect owns execution order and retries; MLflow records each model's run.
The training logic lives in the `*_training` modules, so it is testable
without the orchestration.

Usage:
    uv run cs-train-text
    uv run cs-train-documents
    uv run cs-train-mlp --task all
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
    DATA_PATH,
    DESCRIPTIONS_PATH,
    DOCUMENTS_DIR,
    MLFLOW_TRACKING_URI,
    NN_REPORT_DIR,
    TEXT_MODEL_PATH,
)
from data import load_data
from nn.document_training import (
    DOCUMENT_EXPERIMENT_NAME,
    FINETUNE_EPOCHS,
    HEAD_EPOCHS,
    NUM_WORKERS,
    default_output,
    train_document_cnn,
)
from nn.documents_data import count_documents
from nn.tabular_data import TABULAR_TASKS, make_splits
from nn.tabular_training import MAX_EPOCHS as TABULAR_MAX_EPOCHS
from nn.tabular_training import TABULAR_EXPERIMENT_NAME, train_mlp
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
from settings import get_training_settings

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


@task(retries=2, retry_delay_seconds=10)
def count_documents_task(data_dir: Path) -> dict[str, dict[str, int]]:
    """Count the pages per split and class; retries because the read can fail."""
    return count_documents(data_dir)


def require_every_class(counts: dict[str, dict[str, int]], data_dir: Path) -> None:
    """Fail when any class of any split holds no pages.

    Runs outside the retried task: a missing class does not appear on retry.

    Raises:
        FileNotFoundError: Naming every empty `split/class`.
    """
    empty = [
        f"{split}/{name}"
        for split, classes in counts.items()
        for name, count in classes.items()
        if count == 0
    ]
    if empty:
        raise FileNotFoundError(
            f"no pages for {empty} under {data_dir}; "
            "run `uv run cs-nn-download-documents`"
        )


@task(cache_policy=NO_CACHE)
def document_cnn_task(
    data_dir: Path,
    output: Path,
    report_dir: Path,
    pretrained: bool,
    augment: bool,
    head_epochs: int,
    finetune_epochs: int,
    num_workers: int,
    track: bool,
    device: str | None,
) -> dict[str, Any]:
    """Train and score one CNN variant, then write its bundle to `output`."""
    return train_document_cnn(
        data_dir,
        pretrained=pretrained,
        augment=augment,
        output=output,
        report_dir=report_dir,
        track=track,
        head_epochs=head_epochs,
        finetune_epochs=finetune_epochs,
        num_workers=num_workers,
        device=torch.device(device) if device is not None else None,
    )


@flow(name="document_training")
def document_training_flow(
    data_dir: Path = DOCUMENTS_DIR,
    output: Path | None = None,
    report_dir: Path = NN_REPORT_DIR,
    pretrained: bool = True,
    augment: bool = True,
    head_epochs: int = HEAD_EPOCHS,
    finetune_epochs: int = FINETUNE_EPOCHS,
    num_workers: int = NUM_WORKERS,
    track: bool = True,
    device: str | None = None,
) -> dict[str, Any]:
    """Train one document CNN variant and score it on the test pages.

    Args:
        data_dir: Processed tree from `cs-nn-download-documents`.
        output: Where the bundle is written; the variant's default when `None`,
            so an ablation run never replaces the served model.
        report_dir: Where plots and per-class reports are written.
        pretrained: Start from ImageNet weights (transfer learning).
        augment: Augment the training pages.
        head_epochs: Head-only epochs of a pretrained run.
        finetune_epochs: Upper bound on whole-network epochs.
        num_workers: DataLoader worker processes.
        track: Record the run in the MLflow experiment `nn-documents`.
        device: Torch device name; the best available when `None`.

    Returns:
        The run id, metrics, best epoch and per-epoch timings.
    """
    if track:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(DOCUMENT_EXPERIMENT_NAME)
    output = output if output is not None else default_output(pretrained, augment)
    report_dir.mkdir(parents=True, exist_ok=True)
    counts = count_documents_task(data_dir)
    require_every_class(counts, data_dir)
    logger.info(
        "Pages per split: %s",
        {split: sum(classes.values()) for split, classes in counts.items()},
    )
    return document_cnn_task(
        data_dir,
        output,
        report_dir,
        pretrained,
        augment,
        head_epochs,
        finetune_epochs,
        num_workers,
        track,
        device,
    )


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def build_documents_parser() -> argparse.ArgumentParser:
    """CLI for `cs-train-documents`."""
    parser = argparse.ArgumentParser(
        description="Train the ResNet18 document classifier."
    )
    parser.add_argument("--data", type=Path, default=DOCUMENTS_DIR)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Bundle path; defaults to the served model only for the "
        "pretrained, augmented variant.",
    )
    parser.add_argument("--head-epochs", type=_positive_int, default=HEAD_EPOCHS)
    parser.add_argument(
        "--finetune-epochs",
        type=_positive_int,
        default=FINETUNE_EPOCHS,
        help="Upper bound; early stopping usually ends sooner.",
    )
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    for flag, help_text in (
        (
            "pretrained",
            "Start from ImageNet weights; --no-pretrained trains from scratch.",
        ),
        ("augment", "Augment training pages; --no-augment turns it off."),
        ("track", "Record the run in MLflow; --no-track skips it."),
    ):
        parser.add_argument(
            f"--{flag}",
            action=argparse.BooleanOptionalAction,
            default=True,
            help=help_text,
        )
    return parser


def documents_main() -> None:
    """Entry point for `uv run cs-train-documents`."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(message)s", force=True
    )
    args = build_documents_parser().parse_args()
    document_training_flow(
        data_dir=args.data,
        output=args.output,
        pretrained=args.pretrained,
        augment=args.augment,
        head_epochs=args.head_epochs,
        finetune_epochs=args.finetune_epochs,
        num_workers=args.num_workers,
        track=args.track,
    )


@task(retries=2, retry_delay_seconds=10)
def load_application_task(path: Path) -> pd.DataFrame:
    """Load and clean the application table; retries because the read can fail."""
    return load_data(path)


@task(cache_policy=NO_CACHE)
def mlp_task(
    task_name: str,
    frame: pd.DataFrame,
    test_size: float,
    report_dir: Path,
    epochs: int,
    track: bool,
    device: str | None,
) -> dict[str, Any]:
    """Split the frame for one task, train the MLP and score it on test."""
    result = train_mlp(
        make_splits(task_name, frame, test_size=test_size),
        report_dir=report_dir,
        track=track,
        epochs=epochs,
        device=torch.device(device) if device is not None else None,
    )
    return {
        "run_id": result.run_id,
        "metrics": result.metrics,
        "best_epoch": result.best_epoch,
        "epochs_run": result.epochs_run,
        "n_parameters": result.n_parameters,
    }


@flow(name="tabular_training")
def tabular_training_flow(
    data_path: Path = DATA_PATH,
    tasks: tuple[str, ...] = TABULAR_TASKS,
    report_dir: Path = NN_REPORT_DIR,
    epochs: int = TABULAR_MAX_EPOCHS,
    track: bool = True,
    device: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Train the tabular MLP once per task on the Home Credit applications.

    Args:
        data_path: `application_train.csv`. The test share comes from
            `TrainingSettings` (`CS_TEST_SIZE`), as for the classical models.
        tasks: Any of `TABULAR_TASKS`, run in this order.
        report_dir: Where plots and reports are written.
        epochs: Upper bound on epochs per task.
        track: Record each run in the MLflow experiment `nn-tabular`.
        device: Torch device name; the best available when `None`.

    Returns:
        `{task: {"run_id", "metrics", "best_epoch", "epochs_run", "n_parameters"}}`.
    """
    if track:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(TABULAR_EXPERIMENT_NAME)
    report_dir.mkdir(parents=True, exist_ok=True)
    frame = load_application_task(data_path)
    test_size = get_training_settings().test_size
    results = {
        name: mlp_task(name, frame, test_size, report_dir, epochs, track, device)
        for name in tasks
    }
    for name, result in results.items():
        logger.info("%s: %s", name, result["metrics"])
    return results


def selected_tasks(choice: str) -> tuple[str, ...]:
    """Expand the `--task` value into the tasks to run."""
    return TABULAR_TASKS if choice == "all" else (choice,)


def build_tabular_parser() -> argparse.ArgumentParser:
    """CLI for `cs-train-mlp`."""
    parser = argparse.ArgumentParser(
        description="Train the tabular MLP for default, income type and annuity."
    )
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--task", choices=[*TABULAR_TASKS, "all"], default="all")
    parser.add_argument(
        "--epochs",
        type=_positive_int,
        default=TABULAR_MAX_EPOCHS,
        help="Upper bound; early stopping usually ends sooner.",
    )
    parser.add_argument("--report-dir", type=Path, default=NN_REPORT_DIR)
    parser.add_argument("--device", default=None, help="e.g. cpu or cuda.")
    parser.add_argument(
        "--track",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Record the runs in MLflow; --no-track skips it.",
    )
    return parser


def tabular_main() -> None:
    """Entry point for `uv run cs-train-mlp`."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(message)s", force=True
    )
    args = build_tabular_parser().parse_args()
    tabular_training_flow(
        data_path=args.data,
        tasks=selected_tasks(args.task),
        report_dir=args.report_dir,
        epochs=args.epochs,
        track=args.track,
        device=args.device,
    )


if __name__ == "__main__":
    text_main()
