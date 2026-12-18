"""Model-agnostic training loop shared by the text and document networks.

A batch is `(inputs, targets)`. `inputs` is either one tensor or a tuple of
tensors that is unpacked into `model(*inputs)`, which is how a model taking
`(token_ids, lengths)` fits the same loop as one taking an image batch.

A sequence model returns logits shaped `(batch, vocab, length)` against
targets `(batch, length)`, with -100 at positions the loss ignores, so plain
cross-entropy applies; its validation streams over the batches instead of
keeping every logit.

Training-side only: the plot and MLflow helpers import matplotlib and mlflow
when called, and serving never imports this module.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch import Tensor, nn
from torch.nn.utils import clip_grad_norm_
from torch.optim import Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)

Inputs = Tensor | tuple[Tensor, ...]


@dataclass
class EpochRecord:
    """Metrics of one finished epoch; `lr` is the rate the epoch trained with.

    `val_metric` is the validation score named by `metric_name`.
    """

    epoch: int
    train_loss: float
    val_loss: float
    val_metric: float
    lr: float
    metric_name: str = "macro_f1"


@dataclass(frozen=True)
class ValidationMetric:
    """A validation score of an epoch, from its logits or from its loss.

    Exactly one of `score` and `from_loss` is set. A `from_loss` metric is
    computed batch by batch, so the epoch's logits are never held at once.

    Attributes:
        name: Metric name; logged as `val_{name}`.
        score: `(logits, targets) -> float`, higher is better.
        from_loss: Maps the validation loss to the metric.
    """

    name: str
    score: Callable[[Tensor, Tensor], float] | None = None
    from_loss: Callable[[float], float] | None = None

    def __post_init__(self) -> None:
        """Reject a metric with neither or both scorers."""
        if (self.score is None) == (self.from_loss is None):
            raise ValueError(f"{self.name}: set exactly one of score and from_loss")


def _macro_f1(logits: Tensor, targets: Tensor) -> float:
    return float(
        f1_score(
            targets.cpu().numpy(),
            logits.argmax(dim=1).cpu().numpy(),
            average="macro",
            zero_division=0,
        )
    )


MACRO_F1 = ValidationMetric("macro_f1", _macro_f1)
"""Default metric of `fit`: argmax over the logits, then macro-F1."""

PERPLEXITY = ValidationMetric("perplexity", from_loss=math.exp)
"""exp of the mean loss per target token; for language models."""


def balanced_class_weights(y: np.ndarray, num_classes: int) -> torch.Tensor:
    """Weight each class by `n / (k * count)`, as scikit-learn's "balanced"."""
    weights = compute_class_weight("balanced", classes=np.arange(num_classes), y=y)
    return torch.tensor(weights, dtype=torch.float32)


class EarlyStopping:
    """Stop when validation loss has not improved for `patience` epochs.

    Every improvement writes the model's `state_dict` to `checkpoint_path`, so
    `restore` can bring back the best epoch after training ran past it.

    Attributes:
        best_loss: Lowest validation loss seen so far.
        best_epoch: Epoch at which it was seen: the `epoch` passed to `step`,
            or the 1-based count of `step` calls when none is passed.
    """

    def __init__(
        self, patience: int, checkpoint_path: Path, min_delta: float = 0.0
    ) -> None:
        """Stop after `patience` epochs without a drop larger than `min_delta`."""
        if patience < 1:
            raise ValueError(f"patience must be at least 1, got {patience}")
        self.patience = patience
        self.checkpoint_path = checkpoint_path
        self.min_delta = min_delta
        self.best_loss = math.inf
        self.best_epoch = 0
        self._epoch = 0
        self._bad_epochs = 0

    def step(
        self, val_loss: float, model: nn.Module, *, epoch: int | None = None
    ) -> bool:
        """Record one epoch's validation loss.

        Args:
            val_loss: Validation loss of the epoch that just finished.
            model: The model, saved when this is the best epoch so far.
            epoch: Number of that epoch; defaults to the count of calls.

        Returns:
            `True` when training should stop.
        """
        self._epoch += 1
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_epoch = self._epoch if epoch is None else epoch
            self._bad_epochs = 0
            self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), self.checkpoint_path)
            return False
        self._bad_epochs += 1
        return self._bad_epochs >= self.patience

    def restore(self, model: nn.Module) -> None:
        """Load the best epoch's weights into `model`.

        Raises:
            RuntimeError: When `step` never saved a checkpoint.
        """
        if math.isinf(self.best_loss) or not self.checkpoint_path.is_file():
            raise RuntimeError(f"no checkpoint at {self.checkpoint_path}")
        device = next(model.parameters()).device
        state = torch.load(self.checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(state)


def _to_device(inputs: Inputs, device: torch.device) -> Inputs:
    if isinstance(inputs, Tensor):
        return inputs.to(device)
    return tuple(tensor.to(device) for tensor in inputs)


def _forward(model: nn.Module, inputs: Inputs) -> Tensor:
    if isinstance(inputs, Tensor):
        return model(inputs)
    return model(*inputs)


def _collect(
    model: nn.Module, loader: Iterable, device: torch.device
) -> tuple[Tensor, Tensor]:
    """Return the logits and targets of every batch, concatenated, on `device`."""
    model.eval()
    logits, targets = [], []
    with torch.no_grad():
        for inputs, batch_targets in loader:
            logits.append(_forward(model, _to_device(inputs, device)))
            targets.append(batch_targets.to(device))
    return torch.cat(logits), torch.cat(targets)


def classification_scores(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    prefix: str = "",
) -> dict[str, float]:
    """Return accuracy and macro-F1, keyed `{prefix}_accuracy` when prefixed."""
    head = f"{prefix}_" if prefix else ""
    return {
        f"{head}accuracy": float(accuracy_score(y_true, y_pred)),
        f"{head}macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
    }


def predict(
    model: nn.Module, loader: Iterable, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(y_true, y_pred)` class indices in loader order."""
    logits, targets = _collect(model, loader, device)
    return targets.cpu().numpy(), logits.argmax(dim=1).cpu().numpy()


def evaluate_with_predictions(
    model: nn.Module,
    loader: Iterable,
    device: torch.device,
    *,
    loss_fn: nn.Module | None = None,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Return `(evaluate(...), y_true, y_pred)` from a single pass."""
    loss_fn = loss_fn if loss_fn is not None else nn.CrossEntropyLoss()
    logits, targets = _collect(model, loader, device)
    y_true = targets.cpu().numpy()
    y_pred = logits.argmax(dim=1).cpu().numpy()
    metrics = {
        **classification_scores(y_true, y_pred),
        "loss": float(loss_fn(logits, targets).item()),
    }
    return metrics, y_true, y_pred


def evaluate(
    model: nn.Module,
    loader: Iterable,
    device: torch.device,
    *,
    loss_fn: nn.Module | None = None,
) -> dict[str, float]:
    """Score `model` on every batch of `loader`.

    The loss is computed once over all rows, so it does not depend on how the
    rows were batched, and a class-weighted loss stays exact.

    Args:
        model: Classifier returning logits.
        loader: Batches of `(inputs, targets)`.
        device: Where to run the model.
        loss_fn: Loss to report; plain cross-entropy when `None`. Pass the
            training loss to make validation loss comparable with it.

    Returns:
        `accuracy`, `macro_f1` and `loss`.
    """
    return evaluate_with_predictions(model, loader, device, loss_fn=loss_fn)[0]


def validate(
    model: nn.Module,
    loader: Iterable,
    device: torch.device,
    *,
    loss_fn: nn.Module,
    metric: ValidationMetric = MACRO_F1,
) -> dict[str, float]:
    """Return `{"loss", metric.name}` over every batch of `loader` in one pass."""
    if metric.from_loss is not None:
        loss = _streamed_loss(model, loader, device, loss_fn)
        return {"loss": loss, metric.name: metric.from_loss(loss)}
    logits, targets = _collect(model, loader, device)
    return {
        "loss": float(loss_fn(logits, targets).item()),
        metric.name: metric.score(logits, targets),
    }


def _row_weight(loss_fn: nn.Module, targets: Tensor) -> float:
    """Denominator a mean-reduced loss used for this batch.

    A class-weighted cross-entropy divides by the sum of its rows' class
    weights, not by the row count, and every loss skips targets equal to its
    `ignore_index`; weighting batches by that sum makes the epoch average
    equal the loss over all rows at once.
    """
    targets = targets[targets != getattr(loss_fn, "ignore_index", -100)]
    weight = getattr(loss_fn, "weight", None)
    if isinstance(weight, Tensor):
        return float(weight[targets].sum())
    return float(targets.numel())


def _streamed_loss(
    model: nn.Module, loader: Iterable, device: torch.device, loss_fn: nn.Module
) -> float:
    """Mean loss over every batch, each weighted by its `_row_weight`."""
    model.eval()
    total, denominator = 0.0, 0.0
    with torch.no_grad():
        for inputs, targets in loader:
            targets = targets.to(device)
            loss = loss_fn(_forward(model, _to_device(inputs, device)), targets)
            weight = _row_weight(loss_fn, targets)
            total += loss.item() * weight
            denominator += weight
    return total / denominator


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    clip_norm: float,
) -> float:
    model.train()
    total, denominator = 0.0, 0.0
    for inputs, targets in loader:
        targets = targets.to(device)
        optimizer.zero_grad()
        loss = loss_fn(_forward(model, _to_device(inputs, device)), targets)
        loss.backward()
        clip_grad_norm_(model.parameters(), clip_norm)
        optimizer.step()
        weight = _row_weight(loss_fn, targets)
        total += loss.item() * weight
        denominator += weight
    return total / denominator


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    epochs: int,
    optimizer: Optimizer,
    scheduler: ReduceLROnPlateau,
    early_stopping: EarlyStopping,
    loss_fn: nn.Module,
    device: torch.device,
    clip_norm: float,
    on_epoch: Callable[[EpochRecord], None] | None = None,
    first_epoch: int = 1,
    metric: ValidationMetric = MACRO_F1,
) -> list[EpochRecord]:
    """Train until `epochs` run out or early stopping fires.

    Each epoch trains, measures validation loss with `loss_fn` and `metric`
    from one pass over `val_loader`, steps the
    scheduler on that loss and asks `early_stopping` whether to stop. On return
    the model holds the weights of the best validation epoch, not the last one.

    Args:
        model: Model already moved to `device`.
        train_loader: Training batches.
        val_loader: Validation batches.
        epochs: Upper bound on the number of epochs.
        optimizer: Optimizer over `model`'s parameters.
        scheduler: Lowers the learning rate when validation loss plateaus.
        early_stopping: Decides when to stop and keeps the best weights.
        loss_fn: Training loss, also used for validation loss.
        device: Where batches are moved.
        clip_norm: Maximum total gradient norm per step.
        on_epoch: Called with every finished epoch's record, e.g. to log it.
        first_epoch: Number of the first epoch, so a second training stage
            continues the count of the first.
        metric: Validation score recorded per epoch; it does not drive
            stopping, the loss does.

    Returns:
        One record per epoch that ran.
    """
    if epochs < 1:
        raise ValueError(f"epochs must be at least 1, got {epochs}")
    history: list[EpochRecord] = []
    for epoch in range(first_epoch, first_epoch + epochs):
        # The first parameter group's rate; groups with their own rates are
        # not recorded.
        lr = float(optimizer.param_groups[0]["lr"])
        train_loss = _train_epoch(
            model, train_loader, optimizer, loss_fn, device, clip_norm
        )
        val = validate(model, val_loader, device, loss_fn=loss_fn, metric=metric)
        record = EpochRecord(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val["loss"],
            val_metric=val[metric.name],
            lr=lr,
            metric_name=metric.name,
        )
        history.append(record)
        logger.info(
            "epoch %d  train_loss %.4f  val_loss %.4f  val_%s %.4f  lr %.2e",
            epoch,
            train_loss,
            record.val_loss,
            record.metric_name,
            record.val_metric,
            lr,
        )
        if on_epoch is not None:
            on_epoch(record)
        scheduler.step(record.val_loss)
        if early_stopping.step(record.val_loss, model, epoch=epoch):
            logger.info(
                "Early stopping after epoch %d; best epoch %d (val_loss %.4f).",
                epoch,
                early_stopping.best_epoch,
                early_stopping.best_loss,
            )
            break
    early_stopping.restore(model)
    return history


def plot_learning_curves(
    history: Sequence[EpochRecord], path: Path, *, best_epoch: int | None = None
) -> None:
    """Plot train and validation loss, the validation metric and the best epoch.

    Args:
        history: Output of `fit`.
        path: PNG to write; parent directories are created.
        best_epoch: Epoch to mark, normally `EarlyStopping.best_epoch`; the
            lowest validation loss when `None`.
    """
    if not history:
        raise ValueError("cannot plot an empty history")
    epochs = [record.epoch for record in history]
    if best_epoch is None:
        best_epoch = min(history, key=lambda record: record.val_loss).epoch
    elif best_epoch not in epochs:
        raise ValueError(f"best_epoch {best_epoch} is not in the history")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    name = history[0].metric_name
    fig, (loss_ax, metric_ax) = plt.subplots(1, 2, figsize=(11, 4))
    loss_ax.plot(epochs, [r.train_loss for r in history], marker="o", label="train")
    loss_ax.plot(epochs, [r.val_loss for r in history], marker="o", label="val")
    metric_ax.plot(epochs, [r.val_metric for r in history], marker="o", color="C2")
    for ax in (loss_ax, metric_ax):
        ax.axvline(best_epoch, color="grey", linestyle="--", label="best epoch")
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    loss_ax.set_ylabel("loss")
    loss_ax.set_title("Loss")
    loss_ax.legend()
    metric_ax.set_ylabel(name)
    metric_ax.set_title(f"Validation {name}")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_history_overlay(
    histories: Mapping[str, Sequence[EpochRecord]],
    path: Path,
    *,
    best_epochs: Mapping[str, int] | None = None,
) -> Path:
    """Plot several training histories on one figure, one colour per label.

    Left: train loss (dashed) and validation loss (solid). Right: the
    validation metric, which every history must share. A label's best epoch
    is marked with a dotted line in its colour.

    Args:
        histories: `{label: output of fit}`.
        path: PNG to write; parent directories are created.
        best_epochs: `{label: epoch}` to mark; labels left out are not marked.

    Returns:
        `path`.
    """
    if not histories:
        raise ValueError("no histories to plot")
    best_epochs = best_epochs or {}
    names = set()
    for label, history in histories.items():
        if not history:
            raise ValueError(f"history {label!r} is empty")
        names.add(history[0].metric_name)
        best = best_epochs.get(label)
        if best is not None and best not in {r.epoch for r in history}:
            raise ValueError(f"best epoch {best} is not in history {label!r}")
    if len(names) != 1:
        raise ValueError(f"histories record different metrics: {sorted(names)}")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    name = names.pop()
    fig, (loss_ax, metric_ax) = plt.subplots(1, 2, figsize=(11, 4))
    for index, (label, history) in enumerate(histories.items()):
        colour = f"C{index}"
        epochs = [r.epoch for r in history]
        loss_ax.plot(
            epochs,
            [r.train_loss for r in history],
            linestyle="--",
            color=colour,
            label=f"{label} train",
        )
        loss_ax.plot(
            epochs,
            [r.val_loss for r in history],
            marker="o",
            color=colour,
            label=f"{label} val",
        )
        metric_ax.plot(
            epochs,
            [r.val_metric for r in history],
            marker="o",
            color=colour,
            label=label,
        )
        if label in best_epochs:
            for ax in (loss_ax, metric_ax):
                ax.axvline(best_epochs[label], color=colour, linestyle=":")
    for ax in (loss_ax, metric_ax):
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    loss_ax.set_ylabel("loss")
    loss_ax.set_title("Loss")
    metric_ax.set_ylabel(name)
    metric_ax.set_title(f"Validation {name}")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_confusion_matrix(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    classes: Sequence[str],
    path: Path,
) -> None:
    """Plot a confusion matrix normalised over each true class.

    Row normalisation shows recall per class, which raw counts hide when one
    class dominates.

    Args:
        y_true: True class indices.
        y_pred: Predicted class indices.
        classes: Class names in index order.
        path: PNG to write; parent directories are created.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    size = max(5.0, 0.6 * len(classes))
    fig, ax = plt.subplots(figsize=(size, size))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        display_labels=list(classes),
        normalize="true",
        values_format=".2f",
        xticks_rotation="vertical",
        colorbar=False,
        ax=ax,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_test_report(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    classes: Sequence[str],
    report_dir: Path,
    prefix: str,
    track: bool,
) -> None:
    """Write `{prefix}_confusion_matrix.png` and `{prefix}_classification_report.txt`.

    Both are logged to the active MLflow run when `track` is set.
    """
    confusion = report_dir / f"{prefix}_confusion_matrix.png"
    plot_confusion_matrix(y_true, y_pred, classes, confusion)
    text = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=list(classes),
        digits=4,
        zero_division=0,
    )
    report = report_dir / f"{prefix}_classification_report.txt"
    report.write_text(text, encoding="utf-8", newline="\n")
    logger.info("%s test report:\n%s", prefix, text)
    if track:
        import mlflow

        mlflow.log_artifact(str(confusion))
        mlflow.log_artifact(str(report))


@contextmanager
def mlflow_run(track: bool, run_name: str) -> Iterator[str | None]:
    """Open an MLflow run and yield its id; yield `None` without tracking.

    A run left by an exception is closed as failed.
    """
    if not track:
        yield None
        return
    import mlflow

    with mlflow.start_run(run_name=run_name) as run:
        yield run.info.run_id


def mlflow_epoch_logger(track: bool) -> Callable[[EpochRecord], None] | None:
    """Return an `on_epoch` callback logging each record with `step=epoch`."""
    if not track:
        return None
    import mlflow

    def log(record: EpochRecord) -> None:
        mlflow.log_metrics(
            {
                "train_loss": record.train_loss,
                "val_loss": record.val_loss,
                f"val_{record.metric_name}": record.val_metric,
                "lr": record.lr,
            },
            step=record.epoch,
        )

    return log
