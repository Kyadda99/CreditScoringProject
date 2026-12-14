"""Train the tabular MLP for one task and score it on that task's test rows.

The network is the same for every task; the task decides the output width,
the loss, the validation metric and the test metrics:

- binary (`TARGET`): one logit, `BCEWithLogitsLoss` with `pos_weight`, PR-AUC;
  the decision threshold is chosen on the validation rows by the business
  cost, as for the classical models;
- multiclass (`NAME_INCOME_TYPE`): one logit per class, class-balanced
  cross-entropy, macro-F1;
- regression (`AMT_ANNUITY`): one output, mean squared error on the
  standardised log annuity, R2 / RMSE / MAE in currency.
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import Tensor, nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset

from evaluation import choose_threshold, evaluate, evaluate_regression
from nn.device import SEED, seed_everything, select_device
from nn.tabular_data import MULTICLASS_CLASSES, TabularEncoder, TabularSplits
from nn.tabular_model import TabularMLP
from nn.training import (
    MACRO_F1,
    EarlyStopping,
    EpochRecord,
    ValidationMetric,
    balanced_class_weights,
    classification_scores,
    fit,
    mlflow_epoch_logger,
    mlflow_run,
    plot_learning_curves,
    write_test_report,
)

logger = logging.getLogger(__name__)

# Two layers narrowing 256 -> 128: wide enough for ~70 numeric inputs plus
# ~70 embedding units, small enough to train in minutes on 200k rows.
HIDDEN_SIZES: tuple[int, ...] = (256, 128)
# Batch normalisation already regularises; a light dropout on top.
DROPOUT = 0.2
# Large batches suit 200k rows; about 400 updates per epoch.
BATCH_SIZE = 512
# Adam's usual starting point.
LEARNING_RATE = 1e-3
# Mild L2; the embeddings of rare levels would shrink to zero under more.
WEIGHT_DECAY = 1e-5
# An upper bound only; early stopping ends the run before it.
MAX_EPOCHS = 40
# Longer than the LR patience, so a plateau gets one cut and two epochs at
# the halved rate before stopping.
PATIENCE = 5
# Halve the rate after three epochs without improvement (the scheduler cuts
# once the count exceeds its patience).
LR_FACTOR = 0.5
LR_PATIENCE = 2
# The common bound; keeps an early large step from blowing up the weights.
CLIP_NORM = 1.0
# Inputs are encoded up front, so worker processes would only add start-up time.
NUM_WORKERS = 0
# A standardised log annuity outside the training range by more than this is
# clipped before exp(), so a wild output cannot overflow.
DECODE_CLIP_SD = 5.0

TABULAR_EXPERIMENT_NAME = "nn-tabular"

_EVAL_BATCH = 4096


class TabularDataset(Dataset):
    """Rows as `((numeric, codes), target)` for the shared training loop."""

    def __init__(self, numeric: np.ndarray, codes: np.ndarray, targets: Tensor) -> None:
        """Hold the encoded inputs and targets as tensors."""
        self.numeric = torch.from_numpy(numeric)
        self.codes = torch.from_numpy(codes)
        self.targets = targets

    def __len__(self) -> int:
        """Number of rows."""
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[tuple[Tensor, Tensor], Tensor]:
        """Return one row."""
        return (self.numeric[index], self.codes[index]), self.targets[index]


class TargetCodec:
    """Targets to training tensors and network outputs back to predictions.

    Attributes:
        task: The task it was fitted for.
        classes: Class names in output order (multiclass only).
        output_dim: Width of the network's output layer.
    """

    def __init__(self) -> None:
        """Create an unfitted codec."""
        self.task = ""
        self.classes: tuple[str, ...] = ()
        self.output_dim = 1
        self._mean = 0.0
        self._std = 1.0
        self._z_range = (0.0, 0.0)

    def fit(self, task: str, y_train: pd.Series) -> TargetCodec:
        """Learn the class order or the log-scale mean and spread from `y_train`."""
        self.task = task
        if task == "multiclass":
            present = set(y_train)
            self.classes = tuple(c for c in MULTICLASS_CLASSES if c in present)
            self.classes += tuple(sorted(present - set(MULTICLASS_CLASSES)))
            self.output_dim = len(self.classes)
        elif task == "regression":
            logged = np.log(y_train.to_numpy(dtype=float))
            self._mean = float(logged.mean())
            self._std = float(logged.std()) or 1.0
            z = (logged - self._mean) / self._std
            self._z_range = (float(z.min()), float(z.max()))
        return self

    def encode(self, y: pd.Series) -> Tensor:
        """Return float `[N, 1]` (binary, regression) or class indices `[N]`.

        Raises:
            ValueError: For a class not seen at fit.
        """
        if self.task == "multiclass":
            lookup = {name: index for index, name in enumerate(self.classes)}
            unknown = set(y) - set(lookup)
            if unknown:
                raise ValueError(f"labels not seen in training: {sorted(unknown)}")
            return torch.tensor(y.map(lookup).to_numpy(), dtype=torch.long)
        values = y.to_numpy(dtype=float)
        if self.task == "regression":
            values = (np.log(values) - self._mean) / self._std
        return torch.tensor(values, dtype=torch.float32).unsqueeze(1)

    def decode(self, outputs: Tensor) -> np.ndarray:
        """Return probabilities, class indices or amounts in currency."""
        outputs = outputs.detach().cpu()
        if self.task == "binary":
            return torch.sigmoid(outputs[:, 0]).numpy()
        if self.task == "multiclass":
            return outputs.argmax(dim=1).numpy()
        low, high = self._z_range
        z = outputs[:, 0].double().clamp(low - DECODE_CLIP_SD, high + DECODE_CLIP_SD)
        return np.exp(z.numpy() * self._std + self._mean)


def build_loss(task: str, y_encoded: Tensor, codec: TargetCodec) -> nn.Module:
    """Return the task's loss, weighted from the training targets."""
    if task == "binary":
        positives = float(y_encoded.sum())
        negatives = float(len(y_encoded)) - positives
        return nn.BCEWithLogitsLoss(pos_weight=torch.tensor([negatives / positives]))
    if task == "multiclass":
        weights = balanced_class_weights(y_encoded.numpy(), codec.output_dim)
        return nn.CrossEntropyLoss(weight=weights)
    return nn.MSELoss()


def _pr_auc(logits: Tensor, targets: Tensor) -> float:
    return float(
        average_precision_score(targets[:, 0].cpu().numpy(), logits[:, 0].cpu().numpy())
    )


def _r2(outputs: Tensor, targets: Tensor) -> float:
    residual = float(((targets - outputs) ** 2).sum())
    total = float(((targets - targets.mean()) ** 2).sum())
    return 1.0 - residual / total


def validation_metric(task: str) -> ValidationMetric:
    """Return the score recorded per epoch for `task`."""
    if task == "binary":
        return ValidationMetric("pr_auc", _pr_auc)
    if task == "multiclass":
        return MACRO_F1
    return ValidationMetric("r2_log", _r2)


@dataclass
class MLPResult:
    """Outcome of one `train_mlp` run."""

    task: str
    run_id: str | None
    metrics: dict[str, float]
    best_epoch: int
    epochs_run: int
    n_parameters: int
    history: list[EpochRecord]


def _loader(dataset: TabularDataset, *, batch_size: int, seed: int) -> DataLoader:
    # drop_last: a one-row batch would make BatchNorm raise in train mode.
    # Own generator: the order must not depend on how much randomness the
    # model's initialisation consumed.
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        drop_last=len(dataset) > batch_size,
        num_workers=NUM_WORKERS,
    )


def _dataset(
    encoder: TabularEncoder, codec: TargetCodec, X: pd.DataFrame, y: pd.Series
) -> TabularDataset:
    numeric, codes = encoder.transform(X)
    return TabularDataset(numeric, codes, codec.encode(y))


@dataclass
class FittedMLP:
    """A trained network with the encoder and codec fitted beside it."""

    encoder: TabularEncoder
    codec: TargetCodec
    model: TabularMLP
    history: list[EpochRecord]
    best_epoch: int
    best_val_loss: float
    n_parameters: int
    device: torch.device
    loss_name: str

    def outputs(self, X: pd.DataFrame) -> Tensor:
        """Return the raw network outputs for raw rows `X`, on the CPU."""
        numeric, codes = self.encoder.transform(X)
        self.model.eval()
        chunks = []
        with torch.no_grad():
            for start in range(0, len(X), _EVAL_BATCH):
                stop = start + _EVAL_BATCH
                chunks.append(
                    self.model(
                        torch.from_numpy(numeric[start:stop]).to(self.device),
                        torch.from_numpy(codes[start:stop]).to(self.device),
                    ).cpu()
                )
        if not chunks:
            return torch.zeros(0, self.codec.output_dim)
        return torch.cat(chunks)


def fit_tabular(
    task: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    *,
    features: tuple[str, ...],
    excluded: tuple[str, ...] = (),
    hidden_sizes: Sequence[int] = HIDDEN_SIZES,
    dropout: float | None = None,
    epochs: int = MAX_EPOCHS,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    device: torch.device | None = None,
    seed: int = SEED,
    on_epoch: Callable[[EpochRecord], None] | None = None,
) -> FittedMLP:
    """Fit encoder, codec and network on training rows; stop on validation loss.

    Args:
        task: One of `TABULAR_TASKS`.
        X_train: Raw training rows.
        y_train: Training targets.
        X_val: Raw validation rows, used for early stopping only.
        y_val: Validation targets.
        features: Derived features to compute.
        excluded: Columns kept out of the inputs.
        hidden_sizes: Units per hidden layer.
        dropout: Dropout rate; `DROPOUT` when `None`.
        epochs: Upper bound on epochs.
        batch_size: Training batch size; `BATCH_SIZE` when `None`.
        learning_rate: Adam's rate; `LEARNING_RATE` when `None`.
        device: Where to train; `select_device()` when `None`.
        seed: Torch, NumPy and Python seed.
        on_epoch: Called with every finished epoch's record.

    Returns:
        The network at its best validation epoch, with its encoder and codec.
    """
    seed_everything(seed)
    device = device if device is not None else select_device()
    encoder = TabularEncoder(features, excluded).fit(X_train)
    codec = TargetCodec().fit(task, y_train)
    train_set = _dataset(encoder, codec, X_train, y_train)
    val_set = _dataset(encoder, codec, X_val, y_val)
    model = TabularMLP(
        encoder.cardinalities,
        train_set.numeric.shape[1],
        hidden_sizes,
        codec.output_dim,
        DROPOUT if dropout is None else dropout,
    ).to(device)
    loss_fn = build_loss(task, train_set.targets, codec).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE if learning_rate is None else learning_rate,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE
    )
    with tempfile.TemporaryDirectory() as tmp:
        stopper = EarlyStopping(
            patience=PATIENCE, checkpoint_path=Path(tmp) / "best_model.pt"
        )
        history = fit(
            model,
            _loader(train_set, batch_size=batch_size or BATCH_SIZE, seed=seed),
            DataLoader(val_set, batch_size=_EVAL_BATCH),
            epochs=epochs,
            optimizer=optimizer,
            scheduler=scheduler,
            early_stopping=stopper,
            loss_fn=loss_fn,
            device=device,
            clip_norm=CLIP_NORM,
            on_epoch=on_epoch,
            metric=validation_metric(task),
        )
    return FittedMLP(
        encoder=encoder,
        codec=codec,
        model=model,
        history=history,
        best_epoch=stopper.best_epoch,
        best_val_loss=stopper.best_loss,
        n_parameters=sum(p.numel() for p in model.parameters()),
        device=device,
        loss_name=type(loss_fn).__name__,
    )


def _test_metrics(
    splits: TabularSplits,
    codec: TargetCodec,
    val_outputs: Tensor,
    test_outputs: Tensor,
    report_dir: Path,
    run_name: str,
    track: bool,
) -> dict[str, float]:
    if splits.task == "binary":
        threshold, _ = choose_threshold(
            splits.y_val.to_numpy(), codec.decode(val_outputs)
        )
        scores = evaluate(
            splits.y_test.to_numpy(), codec.decode(test_outputs), threshold
        )
    elif splits.task == "multiclass":
        y_true = codec.encode(splits.y_test).numpy()
        y_pred = codec.decode(test_outputs)
        scores = classification_scores(y_true, y_pred)
        write_test_report(y_true, y_pred, codec.classes, report_dir, run_name, track)
    else:
        from report_plots import plot_residuals

        predictions = codec.decode(test_outputs)
        scores = evaluate_regression(splits.y_test.to_numpy(), predictions)
        path = plot_residuals(
            splits.y_test.to_numpy(),
            {run_name: predictions},
            report_dir / f"{run_name}_residuals.png",
        )
        if track:
            import mlflow

            mlflow.log_artifact(str(path))
    return {f"test_{name}": float(value) for name, value in scores.items()}


def train_mlp(
    splits: TabularSplits,
    *,
    report_dir: Path,
    track: bool,
    hidden_sizes: Sequence[int] = HIDDEN_SIZES,
    epochs: int = MAX_EPOCHS,
    device: torch.device | None = None,
    run_name: str | None = None,
) -> MLPResult:
    """Train the MLP for `splits.task` and score it once on the test rows.

    The encoder, the target codec and the loss weights are fitted on the
    training rows only. Validation loss drives the LR scheduler and early
    stopping; the best validation epoch is the one scored on test.

    Args:
        splits: Rows and input contract from `make_splits`.
        report_dir: Where the plots and reports are written.
        track: Log to the active MLflow experiment.
        hidden_sizes: Units per hidden layer.
        epochs: Upper bound on epochs.
        device: Where to train; `select_device()` when `None`.
        run_name: MLflow run name and report prefix; `mlp_<task>` when `None`.

    Returns:
        The run's metrics, epochs and size.
    """
    run_name = run_name or f"mlp_{splits.task}"
    report_dir.mkdir(parents=True, exist_ok=True)
    with mlflow_run(track, run_name) as run_id:
        fitted = fit_tabular(
            splits.task,
            splits.X_train,
            splits.y_train,
            splits.X_val,
            splits.y_val,
            features=splits.features,
            excluded=splits.excluded,
            hidden_sizes=hidden_sizes,
            epochs=epochs,
            device=device,
            on_epoch=mlflow_epoch_logger(track),
        )
        metrics = _test_metrics(
            splits,
            fitted.codec,
            fitted.outputs(splits.X_val),
            fitted.outputs(splits.X_test),
            report_dir,
            run_name,
            track,
        )
        metrics |= {
            "best_epoch": float(fitted.best_epoch),
            "epochs_run": float(len(fitted.history)),
            "best_val_loss": fitted.best_val_loss,
        }
        curves = report_dir / f"{run_name}_learning_curves.png"
        plot_learning_curves(fitted.history, curves, best_epoch=fitted.best_epoch)
        if track:
            import mlflow

            mlflow.log_params(_params(splits, fitted, hidden_sizes, epochs))
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(curves))

    logger.info(
        "%s: best epoch %d of %d; %s",
        run_name,
        fitted.best_epoch,
        len(fitted.history),
        metrics,
    )
    return MLPResult(
        task=splits.task,
        run_id=run_id,
        metrics=metrics,
        best_epoch=fitted.best_epoch,
        epochs_run=len(fitted.history),
        n_parameters=fitted.n_parameters,
        history=fitted.history,
    )


def _params(
    splits: TabularSplits,
    fitted: FittedMLP,
    hidden_sizes: Sequence[int],
    epochs: int,
) -> dict[str, Any]:
    return {
        "task": splits.task,
        "hidden_sizes": str(list(hidden_sizes)),
        "dropout": DROPOUT,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "max_epochs": epochs,
        "patience": PATIENCE,
        "lr_factor": LR_FACTOR,
        "lr_patience": LR_PATIENCE,
        "clip_norm": CLIP_NORM,
        "loss": fitted.loss_name,
        "device": fitted.device.type,
        "rows_train": len(splits.X_train),
        "rows_val": len(splits.X_val),
        "rows_test": len(splits.X_test),
        "n_numeric_columns": len(fitted.encoder.numeric_names),
        "n_categorical_columns": len(fitted.encoder.categorical_names),
        "n_parameters": fitted.n_parameters,
        "excluded": ",".join(splits.excluded) or "none",
    }
