"""Fine-tune DistilBERT on the loan-purpose split, scored like the LSTM.

DistilBERT arrives pretrained on English text; here every weight is updated
on the training descriptions with a small learning rate. Training runs
through the same loop, loss, early stopping and test report as the LSTM, so
the three rows (TF-IDF, LSTM, DistilBERT) compare directly. Offline only:
nothing here is served.
"""

from __future__ import annotations

import argparse
import logging
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset

from config import (
    DESCRIPTIONS_PATH,
    MLFLOW_TRACKING_URI,
    NN_MODEL_DIR,
    NN_REPORT_DIR,
)
from nn.device import SEED, seed_everything, select_device
from nn.text_data import load_descriptions, split_frame
from nn.text_training import TEXT_EXPERIMENT_NAME, _indices, label_classes
from nn.training import (
    EarlyStopping,
    balanced_class_weights,
    evaluate_with_predictions,
    fit,
    mlflow_epoch_logger,
    mlflow_run,
    plot_learning_curves,
    write_test_report,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

BERT_CHECKPOINT = "distilbert/distilbert-base-uncased"
BERT_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
# The LSTM's length, counted here in WordPiece tokens with [CLS] and [SEP], so
# slightly more texts are cut; the cut share is logged.
MAX_LEN = 128
# Fits the 8 GB GPU at MAX_LEN without gradient accumulation.
BATCH_SIZE = 32
# Usual fine-tuning range for BERT models; larger steps erase the pretraining.
LEARNING_RATE = 2e-5
# AdamW's decoupled decay, the setting BERT was pretrained with.
WEIGHT_DECAY = 0.01
# A pretrained model converges in a few passes over 80k texts.
MAX_EPOCHS = 3
# Stop at the first epoch whose validation loss does not improve.
PATIENCE = 1
# fit() requires a scheduler. With PATIENCE 1 the epoch that would trigger a
# cut also stops training, so the rate stays at LEARNING_RATE.
LR_FACTOR = 0.5
LR_PATIENCE = 0
CLIP_NORM = 1.0
BERT_RUN_NAME = "distilbert"
BERT_OUTPUT_DIR = NN_MODEL_DIR / "distilbert"


class TokenizedTexts(Dataset):
    """Texts tokenised once, padded to `max_len`; items are `((ids, mask), label)`."""

    def __init__(
        self,
        texts: Sequence[str],
        labels: np.ndarray,
        tokenizer: PreTrainedTokenizerBase,
        max_len: int,
    ) -> None:
        """Tokenise `texts` with truncation at `max_len`; count the cut ones."""
        lengths = tokenizer(list(texts))["input_ids"]
        self.truncated = sum(len(ids) > max_len for ids in lengths)
        encoded = tokenizer(
            list(texts),
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.input_ids = encoded["input_ids"]
        self.attention_mask = encoded["attention_mask"]
        self.labels = torch.as_tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        """Number of texts."""
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[tuple[Tensor, Tensor], Tensor]:
        """Return `((input_ids, attention_mask), label)` of one text."""
        return (self.input_ids[index], self.attention_mask[index]), self.labels[index]

    @staticmethod
    def collate(
        batch: Sequence[tuple[tuple[Tensor, Tensor], Tensor]],
    ) -> tuple[tuple[Tensor, Tensor], Tensor]:
        """Stack a batch and drop the padding columns no text in it uses."""
        ids = torch.stack([item[0][0] for item in batch])
        mask = torch.stack([item[0][1] for item in batch])
        width = int(mask.sum(dim=1).max())
        labels = torch.stack([item[1] for item in batch])
        return (ids[:, :width], mask[:, :width]), labels


class BertTextClassifier(nn.Module):
    """A Hugging Face sequence classifier that returns plain logits."""

    def __init__(self, model: nn.Module) -> None:
        """Wrap a `...ForSequenceClassification` model."""
        super().__init__()
        self.model = model

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """Return logits of shape `(batch, num_labels)`."""
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def load_pretrained(
    classes: Sequence[str],
) -> tuple[BertTextClassifier, PreTrainedTokenizerBase]:
    """Download DistilBERT with a fresh head of `len(classes)` outputs.

    The head is initialised randomly, so the seed is set first.
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    seed_everything(SEED)
    # use_kernels=False: the default fetches unpinned kernel code from the Hub.
    model = AutoModelForSequenceClassification.from_pretrained(
        BERT_CHECKPOINT,
        revision=BERT_REVISION,
        num_labels=len(classes),
        id2label=dict(enumerate(classes)),
        label2id={name: i for i, name in enumerate(classes)},
        use_kernels=False,
    )
    tokenizer = AutoTokenizer.from_pretrained(BERT_CHECKPOINT, revision=BERT_REVISION)
    return BertTextClassifier(model), tokenizer


def _loader(
    frame: pd.DataFrame,
    classes: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    *,
    shuffle: bool,
) -> DataLoader:
    dataset = TokenizedTexts(
        list(frame["text"]), _indices(frame["label"], classes), tokenizer, MAX_LEN
    )
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        collate_fn=TokenizedTexts.collate,
        generator=torch.Generator().manual_seed(SEED) if shuffle else None,
    )


def train_bert(
    splits: dict[str, pd.DataFrame],
    classes: Sequence[str],
    model: BertTextClassifier,
    tokenizer: PreTrainedTokenizerBase,
    *,
    report_dir: Path,
    track: bool,
    output: Path | None,
    epochs: int = MAX_EPOCHS,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Fine-tune `model` on train, stop on validation loss, score it on test.

    Loss is cross-entropy with balanced class weights, as for the LSTM. The
    best validation epoch is restored before the test split is read.

    Args:
        splits: `train`, `val` and `test` frames from `split_frame`.
        classes: Class names in output-index order.
        model: The classifier to fine-tune; its head has `len(classes)` outputs.
        tokenizer: The tokenizer that matches `model`.
        report_dir: Where the learning curves and the test report are written.
        track: Log to the active MLflow experiment.
        output: Where the fine-tuned model and tokenizer are saved; `None`
            saves nothing.
        epochs: Upper bound on epochs.
        device: Where to train; `select_device()` when `None`.

    Returns:
        `{"run_id", "metrics", "best_epoch", "epochs_run", "history",
        "n_parameters"}`.
    """
    seed_everything(SEED)
    device = device if device is not None else select_device()
    train, val, test = splits["train"], splits["val"], splits["test"]
    model = model.to(device)
    n_parameters = sum(p.numel() for p in model.parameters())

    weights = balanced_class_weights(_indices(train["label"], classes), len(classes))
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE
    )
    train_loader = _loader(train, classes, tokenizer, shuffle=True)
    val_loader = _loader(val, classes, tokenizer, shuffle=False)

    with (
        mlflow_run(track, BERT_RUN_NAME) as run_id,
        tempfile.TemporaryDirectory() as tmp,
    ):
        stopper = EarlyStopping(
            patience=PATIENCE, checkpoint_path=Path(tmp) / "best_model.pt"
        )
        if track:
            import mlflow

            mlflow.log_params(
                {
                    "checkpoint": BERT_CHECKPOINT,
                    "revision": BERT_REVISION,
                    "max_len": MAX_LEN,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LEARNING_RATE,
                    "weight_decay": WEIGHT_DECAY,
                    "max_epochs": epochs,
                    "patience": PATIENCE,
                    "lr_factor": LR_FACTOR,
                    "lr_patience": LR_PATIENCE,
                    "clip_norm": CLIP_NORM,
                    "loss": "cross_entropy_balanced",
                    "optimizer": "adamw",
                    "device": device.type,
                    "n_parameters": n_parameters,
                    "rows_train": len(train),
                    "rows_test": len(test),
                }
            )
        started = time.perf_counter()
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
            on_epoch=mlflow_epoch_logger(track),
        )
        train_seconds = time.perf_counter() - started

        test_loader = _loader(test, classes, tokenizer, shuffle=False)
        truncated_share = test_loader.dataset.truncated / len(test)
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
            "train_seconds": train_seconds,
            "test_truncated_share": truncated_share,
        }
        if output is not None:
            model.model.config.id2label = dict(enumerate(classes))
            model.model.config.label2id = {name: i for i, name in enumerate(classes)}
            model.model.save_pretrained(output)
            tokenizer.save_pretrained(output)
        if track:
            mlflow.log_metrics(metrics)

        report_dir.mkdir(parents=True, exist_ok=True)
        curves = report_dir / f"{BERT_RUN_NAME}_learning_curves.png"
        plot_learning_curves(history, curves, best_epoch=stopper.best_epoch)
        if track:
            mlflow.log_artifact(str(curves))
        write_test_report(y_test, test_pred, classes, report_dir, BERT_RUN_NAME, track)

    logger.info(
        "%s: best epoch %d of %d; %s",
        BERT_RUN_NAME,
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
        "n_parameters": n_parameters,
    }


def build_parser() -> argparse.ArgumentParser:
    """CLI for `cs-train-bert`."""
    parser = argparse.ArgumentParser(
        description="Fine-tune DistilBERT on the loan-purpose split."
    )
    parser.add_argument("--data", type=Path, default=DESCRIPTIONS_PATH)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--device", default=None, help="e.g. cpu or cuda.")
    parser.add_argument(
        "--save",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=f"Save the fine-tuned model to {BERT_OUTPUT_DIR}; --no-save skips it.",
    )
    parser.add_argument(
        "--track",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Record the run in MLflow; --no-track skips it.",
    )
    return parser


def cli() -> None:
    """Entry point for `uv run cs-train-bert`."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(message)s", force=True
    )
    args = build_parser().parse_args()
    if args.track:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(TEXT_EXPERIMENT_NAME)
    splits = split_frame(load_descriptions(args.data))
    classes = label_classes(splits["train"])
    model, tokenizer = load_pretrained(classes)
    train_bert(
        splits,
        classes,
        model,
        tokenizer,
        report_dir=NN_REPORT_DIR,
        track=args.track,
        output=BERT_OUTPUT_DIR if args.save else None,
        epochs=args.epochs,
        device=torch.device(args.device) if args.device else None,
    )
