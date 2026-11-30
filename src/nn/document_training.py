"""Train and evaluate the ResNet18 document classifier.

A pretrained run trains in two stages: the new head alone on a frozen
backbone, then the whole network at a lower rate so the ImageNet filters
adapt without being overwritten. A run from scratch has nothing to protect and
trains everything in one stage with the same epoch budget. The classes are
balanced, so the loss is plain cross-entropy.
"""

from __future__ import annotations

import logging
import tempfile
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import mlflow
import torch
from PIL import Image
from torch import Tensor, nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset

from config import DOCUMENT_MODEL_PATH, NN_MODEL_DIR
from nn.artifact import save_nn_bundle
from nn.device import SEED, seed_everything, select_device
from nn.documents_data import CLASS_TO_INDEX, DOCUMENT_CLASSES
from nn.image_model import (
    ARCH,
    IMAGE_SIZE,
    build_document_cnn,
    eval_transforms,
    set_backbone_trainable,
    train_transforms,
)
from nn.training import (
    EarlyStopping,
    EpochRecord,
    evaluate_with_predictions,
    fit,
    mlflow_epoch_logger,
    mlflow_run,
    plot_learning_curves,
    write_test_report,
)

logger = logging.getLogger(__name__)

# Fits ResNet18 at 224x224 in 8 GB of GPU memory with room to spare.
BATCH_SIZE = 64
# Adam's usual rate, for a head that starts from random weights.
HEAD_LR = 1e-3
# Ten times lower, so fine-tuning nudges the pretrained filters.
FINETUNE_LR = 1e-4
# A randomly initialised network has no filters to protect.
SCRATCH_LR = 1e-3
# Mild L2; augmentation and early stopping carry most of the regularisation.
WEIGHT_DECAY = 1e-4
# A few epochs fit the head before the backbone is unfrozen.
HEAD_EPOCHS = 3
# An upper bound; early stopping usually ends fine-tuning sooner.
FINETUNE_EPOCHS = 12
# Two epochs without improvement cut the rate first; stopping waits for it.
PATIENCE = 4
# Halve the rate after two epochs without improvement.
LR_FACTOR = 0.5
LR_PATIENCE = 1
# Guards the first fine-tuning steps, when the head's gradients reach the backbone.
CLIP_NORM = 1.0
# Decoding and augmenting PNGs is the bottleneck. Full-network epochs on the
# laptop: 88.9 s with 0 workers, 30.9 s with 2, 25.3 s with 4; spawning 4
# workers adds about a minute once per run.
NUM_WORKERS = 4

DOCUMENT_EXPERIMENT_NAME = "nn-documents"


def run_name(pretrained: bool, augment: bool) -> str:
    """MLflow run name and report prefix of one training variant."""
    start = "pretrained" if pretrained else "scratch"
    augmentation = "aug" if augment else "noaug"
    return f"{ARCH}_{start}_{augmentation}"


def default_output(pretrained: bool, augment: bool) -> Path:
    """Bundle path of a variant; only the shipped one is the served model."""
    if pretrained and augment:
        return DOCUMENT_MODEL_PATH
    return NN_MODEL_DIR / "ablation" / f"{run_name(pretrained, augment)}.pt"


class DocumentImages(Dataset):
    """Pages under `root/<class>/*.png`, labelled by `CLASS_TO_INDEX`.

    `ImageFolder` would number the folders alphabetically, which disagrees with
    the model's output order, so the labels come from the class list instead.
    """

    def __init__(self, root: Path, transform: Callable[[Image.Image], Tensor]) -> None:
        """Index every page; raise `ValueError` if the class folders differ."""
        found = {path.name for path in root.iterdir() if path.is_dir()}
        missing = sorted(set(DOCUMENT_CLASSES) - found)
        unknown = sorted(found - set(DOCUMENT_CLASSES))
        if missing or unknown:
            raise ValueError(
                f"class folders under {root} differ: "
                f"missing {missing}, unknown {unknown}"
            )
        self.transform = transform
        self.samples: list[tuple[Path, int]] = [
            (path, CLASS_TO_INDEX[name])
            for name in DOCUMENT_CLASSES
            for path in sorted((root / name).glob("*.png"))
        ]

    def __len__(self) -> int:
        """Number of pages."""
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        """Transformed page `index` and its class index."""
        path, target = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("L")), target


def make_loaders(
    data_dir: Path,
    *,
    augment: bool,
    num_workers: int,
    batch_size: int = BATCH_SIZE,
) -> dict[str, DataLoader]:
    """Loaders for `train`, `val` and `test`; only train is augmented and shuffled."""
    loaders = {}
    for split in ("train", "val", "test"):
        train = split == "train"
        transform = train_transforms(augment) if train else eval_transforms()
        loaders[split] = DataLoader(
            DocumentImages(data_dir / split, transform),
            batch_size=batch_size,
            shuffle=train,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
            pin_memory=torch.cuda.is_available(),
            generator=torch.Generator().manual_seed(SEED) if train else None,
        )
    return loaders


class _EpochTimer:
    """Records the wall-clock seconds of each epoch, validation included."""

    def __init__(self) -> None:
        self.seconds: list[float] = []
        self._last = time.perf_counter()

    def restart(self) -> None:
        self._last = time.perf_counter()

    def __call__(self, record: EpochRecord) -> None:
        now = time.perf_counter()
        self.seconds.append(now - self._last)
        self._last = now


def _on_epoch(timer: _EpochTimer, track: bool) -> Callable[[EpochRecord], None]:
    log = mlflow_epoch_logger(track)

    def callback(record: EpochRecord) -> None:
        timer(record)
        if log is not None:
            log(record)
            mlflow.log_metric("epoch_seconds", timer.seconds[-1], step=record.epoch)

    return callback


def _adam(parameters: Iterable[nn.Parameter], lr: float) -> torch.optim.Adam:
    return torch.optim.Adam(parameters, lr=lr, weight_decay=WEIGHT_DECAY)


def _scheduler(optimizer: torch.optim.Optimizer) -> ReduceLROnPlateau:
    return ReduceLROnPlateau(
        optimizer, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE
    )


def train_document_cnn(
    data_dir: Path,
    *,
    pretrained: bool,
    augment: bool,
    output: Path,
    report_dir: Path,
    track: bool,
    head_epochs: int = HEAD_EPOCHS,
    finetune_epochs: int = FINETUNE_EPOCHS,
    num_workers: int = NUM_WORKERS,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Train one variant, score it on test and write its bundle to `output`.

    Validation loss drives the LR scheduler and early stopping. Both stages
    share one `EarlyStopping`, so the weights scored on test and saved are the
    best validation epoch of the whole run. The bundle is written before any
    plot, so a plotting failure cannot lose the trained model.

    Args:
        data_dir: Processed tree with `train`, `val` and `test` folders.
        pretrained: Start from ImageNet weights and train in two stages.
        augment: Augment the training pages.
        output: Where the bundle is written.
        report_dir: Where plots and the per-class report are written.
        track: Log to the active MLflow experiment.
        head_epochs: Head-only epochs of a pretrained run.
        finetune_epochs: Upper bound on whole-network epochs of a pretrained
            run; a run from scratch gets `head_epochs + finetune_epochs`.
        num_workers: DataLoader worker processes.
        device: Where to train; `select_device()` when `None`.

    Returns:
        `{"run_id", "metrics", "best_epoch", "epochs_run", "history",
        "epoch_seconds"}`.

    Raises:
        ValueError: When `head_epochs` or `finetune_epochs` is below 1,
            before any data is read.
    """
    for flag, value in (
        ("head_epochs", head_epochs),
        ("finetune_epochs", finetune_epochs),
    ):
        if value < 1:
            raise ValueError(f"{flag} must be at least 1, got {value}")
    seed_everything(SEED)
    device = device if device is not None else select_device()
    name = run_name(pretrained, augment)
    loaders = make_loaders(data_dir, augment=augment, num_workers=num_workers)
    num_classes = len(DOCUMENT_CLASSES)
    model = build_document_cnn(num_classes, pretrained=pretrained).to(device)
    loss_fn = nn.CrossEntropyLoss()
    timer = _EpochTimer()
    rows_train = len(loaders["train"].dataset)
    params = {
        "arch": ARCH,
        "pretrained": pretrained,
        "augment": augment,
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "head_lr": HEAD_LR,
        "finetune_lr": FINETUNE_LR,
        "scratch_lr": SCRATCH_LR,
        "weight_decay": WEIGHT_DECAY,
        "head_epochs": head_epochs,
        "finetune_epochs": finetune_epochs,
        "patience": PATIENCE,
        "lr_factor": LR_FACTOR,
        "lr_patience": LR_PATIENCE,
        "clip_norm": CLIP_NORM,
        "num_workers": num_workers,
        "loss": "cross_entropy",
        "device": device.type,
        "rows_train": rows_train,
        "rows_test": len(loaders["test"].dataset),
    }

    with mlflow_run(track, name) as run_id, tempfile.TemporaryDirectory() as tmp:
        stopper = EarlyStopping(
            patience=PATIENCE, checkpoint_path=Path(tmp) / "best_model.pt"
        )
        if track:
            mlflow.log_params(params)

        def stage(epochs: int, lr: float, first_epoch: int = 1) -> list[EpochRecord]:
            optimizer = _adam([p for p in model.parameters() if p.requires_grad], lr)
            timer.restart()
            return fit(
                model,
                loaders["train"],
                loaders["val"],
                epochs=epochs,
                optimizer=optimizer,
                scheduler=_scheduler(optimizer),
                early_stopping=stopper,
                loss_fn=loss_fn,
                device=device,
                clip_norm=CLIP_NORM,
                on_epoch=_on_epoch(timer, track),
                first_epoch=first_epoch,
            )

        if pretrained:
            set_backbone_trainable(model, False)
            history = stage(head_epochs, HEAD_LR)
            set_backbone_trainable(model, True)
            history += stage(finetune_epochs, FINETUNE_LR, len(history) + 1)
        else:
            history = stage(head_epochs + finetune_epochs, SCRATCH_LR)

        test_scores, y_test, test_pred = evaluate_with_predictions(
            model, loaders["test"], device, loss_fn=loss_fn
        )
        metrics = {
            "test_accuracy": test_scores["accuracy"],
            "test_macro_f1": test_scores["macro_f1"],
            "test_loss": test_scores["loss"],
            "best_epoch": float(stopper.best_epoch),
            "epochs_run": float(len(history)),
            "best_val_loss": stopper.best_loss,
            "mean_epoch_seconds": sum(timer.seconds) / len(timer.seconds),
        }
        save_nn_bundle(
            output,
            model,
            {
                "kind": "document",
                "classes": list(DOCUMENT_CLASSES),
                "image_size": IMAGE_SIZE,
                "arch": ARCH,
                "pretrained": pretrained,
                "augment": augment,
                "metrics": metrics,
                "best_epoch": stopper.best_epoch,
                "epochs_run": len(history),
                "rows_train": rows_train,
                "run_id": run_id,
                "params": params,
            },
        )
        if track:
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(output))

        curves = report_dir / f"{name}_learning_curves.png"
        plot_learning_curves(history, curves, best_epoch=stopper.best_epoch)
        if track:
            mlflow.log_artifact(str(curves))
        write_test_report(y_test, test_pred, DOCUMENT_CLASSES, report_dir, name, track)

    logger.info(
        "%s: best epoch %d of %d; %s", name, stopper.best_epoch, len(history), metrics
    )
    return {
        "run_id": run_id,
        "metrics": metrics,
        "best_epoch": stopper.best_epoch,
        "epochs_run": len(history),
        "history": history,
        "epoch_seconds": list(timer.seconds),
    }
