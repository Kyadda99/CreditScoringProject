"""Shared fine-tuning run and metrics of the text-generation models.

Both generators train through `nn.training.fit` with cross-entropy over
target tokens and perplexity as the validation metric. Training-side only.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from nn.training import (
    PERPLEXITY,
    EarlyStopping,
    EpochRecord,
    fit,
    mlflow_epoch_logger,
    plot_learning_curves,
)

# fit() requires a scheduler. With a stopping patience of 1 the epoch that
# would trigger a cut also stops training, unless validation loss improved by
# less than the scheduler's 1e-4 relative threshold.
LR_FACTOR = 0.5
LR_PATIENCE = 0


@dataclass(frozen=True)
class FineTuneSettings:
    """Optimiser and stopping settings of one fine-tuning run."""

    learning_rate: float
    weight_decay: float
    max_epochs: int
    patience: int
    clip_norm: float = 1.0

    def params(self) -> dict[str, float | int]:
        """Return the settings as MLflow parameters."""
        return asdict(self)


@dataclass
class FineTuneResult:
    """History and timing of a finished `fine_tune` run."""

    history: list[EpochRecord]
    best_epoch: int
    best_val_loss: float
    train_seconds: float


def fine_tune(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    settings: FineTuneSettings,
    *,
    device: torch.device,
    track: bool,
    checkpoint_dir: Path,
) -> FineTuneResult:
    """Train with AdamW until early stopping; restore the best epoch.

    Args:
        model: Model on `device` returning `(batch, vocab, length)` logits.
        train_loader: Batches of `(inputs, targets)`; ignored targets are -100.
        val_loader: Validation batches of the same form.
        settings: Optimiser and stopping settings.
        device: Where batches are moved.
        track: Log every epoch to the active MLflow run.
        checkpoint_dir: Where the best weights are kept during training.

    Returns:
        The epoch history, the best epoch and its loss, and the training time.
    """
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE
    )
    stopper = EarlyStopping(
        patience=settings.patience, checkpoint_path=checkpoint_dir / "best_model.pt"
    )
    started = time.perf_counter()
    history = fit(
        model,
        train_loader,
        val_loader,
        epochs=settings.max_epochs,
        optimizer=optimizer,
        scheduler=scheduler,
        early_stopping=stopper,
        loss_fn=nn.CrossEntropyLoss(),
        device=device,
        clip_norm=settings.clip_norm,
        on_epoch=mlflow_epoch_logger(track),
        metric=PERPLEXITY,
    )
    return FineTuneResult(
        history=history,
        best_epoch=stopper.best_epoch,
        best_val_loss=stopper.best_loss,
        train_seconds=time.perf_counter() - started,
    )


def write_curves(
    result: FineTuneResult, report_dir: Path, run_name: str, track: bool
) -> Path:
    """Write `{run_name}_learning_curves.png`; log it when tracking."""
    path = report_dir / f"{run_name}_learning_curves.png"
    plot_learning_curves(result.history, path, best_epoch=result.best_epoch)
    if track:
        import mlflow

        mlflow.log_artifact(str(path))
    return path


def distinct_n(texts: Sequence[str], n: int = 2) -> float:
    """Share of distinct word n-grams among all n-grams of `texts`; 0 if none."""
    grams = [
        tuple(words[i : i + n])
        for words in (text.split() for text in texts)
        for i in range(len(words) - n + 1)
    ]
    return len(set(grams)) / len(grams) if grams else 0.0


def generation_scores(
    predictions: Sequence[str], references: Sequence[str]
) -> dict[str, float]:
    """Score generated texts against one reference each, on a 0-100 scale.

    ROUGE-1, ROUGE-2 and ROUGE-L are mean F-measures with Porter stemming;
    `bleu2` is sacreBLEU's corpus BLEU over 1- and 2-grams, since titles of
    two or three words have no 4-grams for standard BLEU to count;
    `exact_match` is the share of predictions identical to their reference.

    Raises:
        ValueError: When the two sequences differ in length.
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"got {len(predictions)} predictions for {len(references)} references"
        )
    from rouge_score import rouge_scorer
    from sacrebleu.metrics import BLEU

    names = ("rouge1", "rouge2", "rougeL")
    scorer = rouge_scorer.RougeScorer(list(names), use_stemmer=True)
    totals = dict.fromkeys(names, 0.0)
    for prediction, reference in zip(predictions, references, strict=True):
        scores = scorer.score(reference, prediction)
        for name in names:
            totals[name] += scores[name].fmeasure
    count = len(predictions)
    result = {name: 100 * total / count for name, total in totals.items()}
    bleu = BLEU(max_ngram_order=2)
    result["bleu2"] = bleu.corpus_score(list(predictions), [list(references)]).score
    result["exact_match"] = (
        100 * sum(p == r for p, r in zip(predictions, references, strict=True)) / count
    )
    return result
