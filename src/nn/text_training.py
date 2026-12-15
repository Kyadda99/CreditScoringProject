"""Train and evaluate the loan-purpose LSTM and its TF-IDF baseline.

Both models train on the same split and are scored on the same test texts with
the same metrics, so their numbers compare directly. Macro-F1 is the primary
metric: `debt_consolidation` alone is 56 % of the texts, and accuracy would
reward predicting it everywhere.
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.pipeline import Pipeline
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from nn.artifact import save_nn_bundle
from nn.baseline import build_tfidf_baseline
from nn.device import SEED, seed_everything, select_device
from nn.text_model import TextLSTMClassifier
from nn.tokenizer import EncodedTexts, Vocabulary
from nn.training import (
    EarlyStopping,
    EpochRecord,
    balanced_class_weights,
    classification_scores,
    evaluate_with_predictions,
    fit,
    mlflow_epoch_logger,
    mlflow_run,
    plot_learning_curves,
    write_test_report,
)

logger = logging.getLogger(__name__)

# The 95th percentile of training texts is 121 tokens; truncating the longest
# 5 % keeps the purpose, which borrowers state at the start.
MAX_LEN = 128
# Words seen once are mostly typos and names; dropping them raises validation
# out-of-vocabulary from 0.6 % to 0.7 % of tokens.
MIN_FREQ = 2
# A cap above the ~15.8k words that pass MIN_FREQ, so it never binds on this data.
MAX_VOCAB = 20_000
# Enough dimensions for ~16k words without a pretrained embedding to start from.
EMBED_DIM = 128
# Matches the embedding; bidirectional doubles it to 256 features for the head.
HIDDEN_DIM = 128
# Texts are short and the vocabulary is large, so the embedding overfits first.
DROPOUT = 0.4
# Reading the text both ways lets the last state see the opening words too.
BIDIRECTIONAL = True
# Small enough for many updates per epoch (~1,250 on 80k texts), large enough
# to keep the GPU busy.
BATCH_SIZE = 64
# Adam's usual starting point.
LEARNING_RATE = 1e-3
# Mild L2 on top of dropout; larger values shrink rare-word embeddings to zero.
WEIGHT_DECAY = 1e-5
# An upper bound only; early stopping ends the run well before it.
MAX_EPOCHS = 30
# Two epochs without improvement trigger an LR cut first, so stopping waits for
# the reduced rate to get its own chance.
PATIENCE = 4
# Halve the rate after two epochs without improvement.
LR_FACTOR = 0.5
LR_PATIENCE = 1
# LSTM gradients can explode on long sequences; 1.0 is the common bound.
CLIP_NORM = 1.0
# Texts are encoded up front, so collation is cheap and worker processes,
# which Windows starts by spawning, would only add start-up time.
NUM_WORKERS = 0

TEXT_EXPERIMENT_NAME = "nn-text"
LSTM_RUN_NAME = "lstm"
BASELINE_RUN_NAME = "tfidf_logreg"


@dataclass(frozen=True)
class LSTMConfig:
    """The LSTM settings a depth comparison or a search varies.

    The defaults are the module constants, i.e. the served configuration.
    """

    hidden_dim: int = HIDDEN_DIM
    num_layers: int = 1
    dropout: float = DROPOUT
    learning_rate: float = LEARNING_RATE


DEFAULT_LSTM_CONFIG = LSTMConfig()


def label_classes(train: pd.DataFrame) -> list[str]:
    """Return the class names in output-index order: sorted training labels."""
    return sorted(train["label"].unique())


def _indices(labels: pd.Series, classes: Sequence[str]) -> np.ndarray:
    lookup = {name: index for index, name in enumerate(classes)}
    unknown = set(labels) - set(lookup)
    if unknown:
        raise ValueError(f"labels not seen in training: {sorted(unknown)}")
    return labels.map(lookup).to_numpy()


def baseline_params(pipeline: Pipeline) -> dict[str, Any]:
    """Return the baseline's hyperparameters as MLflow parameters.

    Taken from the pipeline itself, so the record cannot drift from what was
    fitted. Objects (the steps, the tokenizer function) are left out.
    """
    return {
        name: str(value) if isinstance(value, tuple) else value
        for name, value in pipeline.get_params().items()
        if "__" in name and isinstance(value, str | int | float | bool | tuple)
    }


def run_baseline(
    splits: dict[str, pd.DataFrame],
    classes: Sequence[str],
    *,
    report_dir: Path,
    track: bool,
) -> dict[str, Any]:
    """Fit TF-IDF + logistic regression on train; score it on val and test.

    Returns:
        `{"run_id", "metrics"}`; `run_id` is `None` without tracking.
    """
    train, val, test = splits["train"], splits["val"], splits["test"]
    with mlflow_run(track, BASELINE_RUN_NAME) as run_id:
        pipeline = build_tfidf_baseline().fit(
            train["text"], _indices(train["label"], classes)
        )
        y_test = _indices(test["label"], classes)
        test_pred = pipeline.predict(test["text"])
        metrics = {
            **classification_scores(
                _indices(val["label"], classes), pipeline.predict(val["text"]), "val"
            ),
            **classification_scores(y_test, test_pred, "test"),
        }
        if track:
            mlflow.log_params(
                {
                    **baseline_params(pipeline),
                    "n_features": len(pipeline.named_steps["tfidf"].vocabulary_),
                    "rows_train": len(train),
                    "rows_test": len(test),
                }
            )
            mlflow.log_metrics(metrics)
        write_test_report(
            y_test, test_pred, classes, report_dir, BASELINE_RUN_NAME, track
        )
    logger.info("Baseline: %s", metrics)
    return {"run_id": run_id, "metrics": metrics}


def _loader(
    frame: pd.DataFrame,
    classes: Sequence[str],
    vocab: Vocabulary,
    *,
    shuffle: bool,
) -> DataLoader:
    dataset = EncodedTexts(
        list(frame["text"]), _indices(frame["label"], classes), vocab, MAX_LEN
    )
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        collate_fn=EncodedTexts.collate,
        num_workers=NUM_WORKERS,
        generator=torch.Generator().manual_seed(SEED) if shuffle else None,
    )


def _hyperparameters(
    vocab: Vocabulary, num_classes: int, config: LSTMConfig
) -> dict[str, Any]:
    """Constructor arguments of `TextLSTMClassifier`, stored in the artifact."""
    hyperparameters: dict[str, Any] = {
        "vocab_size": len(vocab),
        "embed_dim": EMBED_DIM,
        "hidden_dim": config.hidden_dim,
        "num_classes": num_classes,
        "dropout": config.dropout,
        "bidirectional": BIDIRECTIONAL,
    }
    # Omitted for one layer so a served image built before the key existed
    # can still load a retrained bundle.
    if config.num_layers > 1:
        hyperparameters["num_layers"] = config.num_layers
    return hyperparameters


def train_lstm(
    splits: dict[str, pd.DataFrame],
    classes: Sequence[str],
    *,
    output: Path | None,
    report_dir: Path,
    track: bool,
    epochs: int = MAX_EPOCHS,
    device: torch.device | None = None,
    config: LSTMConfig = DEFAULT_LSTM_CONFIG,
    run_name: str = LSTM_RUN_NAME,
    on_epoch: Callable[[EpochRecord], None] | None = None,
) -> dict[str, Any]:
    """Train the LSTM, score it on the test split and write the bundle.

    The vocabulary is built from the training texts only. Loss is
    cross-entropy with balanced class weights; validation loss drives the LR
    scheduler and early stopping, and the best validation epoch is the one
    scored on test and saved. The bundle is written before any plot, so a
    plotting failure cannot lose the trained model.

    Args:
        splits: `train`, `val` and `test` frames from `split_frame`.
        classes: Class names in output-index order.
        output: Where the bundle is written; `None` writes no bundle.
        report_dir: Where plots and the per-class report are written.
        track: Log to the active MLflow experiment.
        epochs: Upper bound on epochs.
        device: Where to train; `select_device()` when `None`.
        config: Hidden size, depth, dropout and learning rate.
        run_name: MLflow run name and report file prefix.
        on_epoch: Called after every epoch, after the MLflow logger. An
            exception it raises ends training before the test split is read.

    Returns:
        `{"run_id", "metrics", "best_epoch", "epochs_run", "history",
        "n_parameters", "best_val_macro_f1"}`; the last is the validation
        macro-F1 of the restored epoch.
    """
    seed_everything(SEED)
    device = device if device is not None else select_device()
    train, val, test = splits["train"], splits["val"], splits["test"]
    vocab = Vocabulary.build(train["text"], min_freq=MIN_FREQ, max_size=MAX_VOCAB)
    hyperparameters = _hyperparameters(vocab, len(classes), config)

    train_loader = _loader(train, classes, vocab, shuffle=True)
    val_loader = _loader(val, classes, vocab, shuffle=False)

    model = TextLSTMClassifier(**hyperparameters).to(device)
    weights = balanced_class_weights(_indices(train["label"], classes), len(classes))
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=WEIGHT_DECAY
    )
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE
    )

    with (
        mlflow_run(track, run_name) as run_id,
        tempfile.TemporaryDirectory() as tmp,
    ):
        stopper = EarlyStopping(
            patience=PATIENCE, checkpoint_path=Path(tmp) / "best_model.pt"
        )
        if track:
            mlflow.log_params(
                {
                    **hyperparameters,
                    "max_len": MAX_LEN,
                    "min_freq": MIN_FREQ,
                    "max_vocab": MAX_VOCAB,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": config.learning_rate,
                    "weight_decay": WEIGHT_DECAY,
                    "max_epochs": epochs,
                    "patience": PATIENCE,
                    "lr_factor": LR_FACTOR,
                    "lr_patience": LR_PATIENCE,
                    "clip_norm": CLIP_NORM,
                    "loss": "cross_entropy_balanced",
                    "device": device.type,
                    "rows_train": len(train),
                    "rows_test": len(test),
                }
            )

        history = fit(
            model,
            train_loader,
            val_loader,
            epochs=epochs,
            optimizer=optimizer,
            scheduler=scheduler,
            early_stopping=stopper,
            loss_fn=loss_fn,
            device=device,
            clip_norm=CLIP_NORM,
            on_epoch=_chain(mlflow_epoch_logger(track), on_epoch),
        )

        test_loader = _loader(test, classes, vocab, shuffle=False)
        test_scores, y_test, test_pred = evaluate_with_predictions(
            model, test_loader, device, loss_fn=loss_fn
        )
        metrics = {
            "test_accuracy": test_scores["accuracy"],
            "test_macro_f1": test_scores["macro_f1"],
            "test_loss": test_scores["loss"],
            "best_epoch": float(stopper.best_epoch),
            "epochs_run": float(len(history)),
            "best_val_loss": stopper.best_loss,
        }
        if output is not None:
            save_nn_bundle(
                output,
                model,
                {
                    "kind": "text",
                    "classes": list(classes),
                    "vocab": vocab.to_dict(),
                    "max_len": MAX_LEN,
                    "hyperparameters": hyperparameters,
                    "metrics": metrics,
                    "best_epoch": stopper.best_epoch,
                    "epochs_run": len(history),
                    "rows_train": len(train),
                },
            )
        if track:
            mlflow.log_metrics(metrics)
            if output is not None:
                mlflow.log_artifact(str(output))

        curves = report_dir / f"{run_name}_learning_curves.png"
        plot_learning_curves(history, curves, best_epoch=stopper.best_epoch)
        if track:
            mlflow.log_artifact(str(curves))
        write_test_report(y_test, test_pred, classes, report_dir, run_name, track)

    logger.info(
        "%s: best epoch %d of %d; %s",
        run_name,
        stopper.best_epoch,
        len(history),
        metrics,
    )
    return {
        "run_id": run_id,
        "metrics": metrics,
        "best_epoch": stopper.best_epoch,
        "epochs_run": len(history),
        "history": history,
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "best_val_macro_f1": next(
            r.val_metric for r in history if r.epoch == stopper.best_epoch
        ),
    }


def _chain(
    *callbacks: Callable[[EpochRecord], None] | None,
) -> Callable[[EpochRecord], None]:
    def call(record: EpochRecord) -> None:
        for callback in callbacks:
            if callback is not None:
                callback(record)

    return call
