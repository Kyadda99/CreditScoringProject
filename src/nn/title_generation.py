"""Fine-tune T5-small to write the loan title from its description.

An encoder reads the description; a decoder writes the title token by token,
attending to the encoder's output. Generated titles are scored against the
borrower's own with ROUGE, BLEU over 1- and 2-grams and exact match, beside
two baselines that need no model: the most frequent training title, and the
loan purpose written out as a title. Offline only: nothing here is served.

Usage:
    uv run cs-train-title
"""

from __future__ import annotations

import argparse
import logging
import tempfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from config import DESCRIPTIONS_PATH, MLFLOW_TRACKING_URI, NN_MODEL_DIR, NN_REPORT_DIR
from nn.device import SEED, seed_everything, select_device
from nn.generation import FineTuneSettings, fine_tune, generation_scores, write_curves
from nn.hf_models import load_model, load_tokenizer
from nn.text_data import title_splits
from nn.text_training import TEXT_EXPERIMENT_NAME
from nn.training import PERPLEXITY, mlflow_run, validate

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

TITLE_CHECKPOINT = "google-t5/t5-small"
TITLE_REVISION = "df1b051c49625cf57a3d0d8d3863ed4d13564fe4"
# T5 was pretrained with task prefixes; summarising is the nearest task.
TASK_PREFIX = "summarize: "
# T5 tokens of prefix and description; cuts 7% of the test texts.
MAX_SOURCE_LEN = 128
# The longest of 2,000 sampled titles was 7 tokens.
MAX_TARGET_LEN = 16
# Peak 2.3 GB on the 8 GB GPU at MAX_SOURCE_LEN.
BATCH_SIZE = 32
# Common AdamW rate for fine-tuning T5-small; higher than GPT-2's, as usual
# for T5 models. One epoch without improvement stops training.
TITLE_SETTINGS = FineTuneSettings(
    learning_rate=3e-4, weight_decay=0.01, max_epochs=3, patience=1
)
# Beam search keeps the 4 best partial titles at each step.
NUM_BEAMS = 4
# Seeded test texts the pretrained model writes titles for before training.
PRETRAINED_SAMPLE = 1000
N_EXAMPLES = 20
TOP_TITLES = 15
TITLE_RUN_NAME = "t5_title"
TITLE_OUTPUT_DIR = NN_MODEL_DIR / "t5_title"
ROWS = ("t5_fine_tuned", "t5_pretrained", "constant_title", "purpose_name")
_METRIC_PREFIX = {
    "t5_fine_tuned": "test_",
    "t5_pretrained": "pretrained_",
    "constant_title": "baseline_constant_",
    "purpose_name": "baseline_purpose_",
}


def shift_right(labels: Tensor, start_id: int, pad_id: int) -> Tensor:
    """Decoder inputs for teacher forcing: `start_id`, then the labels but the last.

    Ignored label positions (-100) become `pad_id`.
    """
    shifted = labels.new_full(labels.shape, start_id)
    shifted[:, 1:] = labels[:, :-1]
    return shifted.masked_fill(shifted == -100, pad_id)


class TitlePairs(Dataset):
    """Description and title pairs tokenised once."""

    def __init__(
        self,
        texts: Sequence[str],
        titles: Sequence[str],
        tokenizer: PreTrainedTokenizerBase,
        max_source_len: int,
        max_target_len: int,
        *,
        decoder_start_id: int,
    ) -> None:
        """Tokenise `TASK_PREFIX + text` and each title, both truncated."""
        if len(texts) != len(titles):
            raise ValueError(f"got {len(texts)} texts but {len(titles)} titles")
        sources = [TASK_PREFIX + text for text in texts]
        full = tokenizer(sources)["input_ids"]
        self.truncated_sources = sum(len(ids) > max_source_len for ids in full)
        self._sources = tokenizer(sources, truncation=True, max_length=max_source_len)[
            "input_ids"
        ]
        self._targets = tokenizer(
            list(titles), truncation=True, max_length=max_target_len
        )["input_ids"]
        self.pad_id = tokenizer.pad_token_id
        self.decoder_start_id = decoder_start_id

    def __len__(self) -> int:
        """Number of pairs."""
        return len(self._sources)

    def __getitem__(self, index: int) -> tuple[list[int], list[int]]:
        """Return `(source ids, title ids)`."""
        return self._sources[index], self._targets[index]

    def collate(
        self, batch: Sequence[tuple[list[int], list[int]]]
    ) -> tuple[tuple[Tensor, Tensor, Tensor], Tensor]:
        """Build `((input_ids, attention_mask, decoder_input_ids), labels)`.

        Sources are right-padded with the pad id, labels with -100.
        """
        source_width = max(len(source) for source, _ in batch)
        target_width = max(len(target) for _, target in batch)
        input_ids = torch.full((len(batch), source_width), self.pad_id)
        mask = torch.zeros((len(batch), source_width), dtype=torch.long)
        labels = torch.full((len(batch), target_width), -100)
        for row, (source, target) in enumerate(batch):
            input_ids[row, : len(source)] = torch.tensor(source)
            mask[row, : len(source)] = 1
            labels[row, : len(target)] = torch.tensor(target)
        decoder_ids = shift_right(labels, self.decoder_start_id, self.pad_id)
        return (input_ids, mask, decoder_ids), labels


class Seq2SeqWrapper(nn.Module):
    """A Hugging Face encoder-decoder returning per-token logits for `fit`."""

    def __init__(self, model: nn.Module) -> None:
        """Wrap a `...ForConditionalGeneration` model."""
        super().__init__()
        self.model = model

    def forward(
        self, input_ids: Tensor, attention_mask: Tensor, decoder_input_ids: Tensor
    ) -> Tensor:
        """Return logits `(batch, vocab, target length)`."""
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            decoder_input_ids=decoder_input_ids,
        ).logits.transpose(1, 2)


def load_pretrained() -> tuple[Seq2SeqWrapper, PreTrainedTokenizerBase]:
    """Download T5-small and its tokenizer."""
    from transformers import AutoModelForSeq2SeqLM

    model = load_model(AutoModelForSeq2SeqLM, TITLE_CHECKPOINT, TITLE_REVISION)
    return Seq2SeqWrapper(model), load_tokenizer(TITLE_CHECKPOINT, TITLE_REVISION)


def generate_titles(
    model: Seq2SeqWrapper,
    tokenizer: PreTrainedTokenizerBase,
    texts: Sequence[str],
    *,
    device: torch.device,
    batch_size: int,
) -> list[str]:
    """Write one title per text with beam search, in input order."""
    model.eval()
    titles: list[str] = []
    for start in range(0, len(texts), batch_size):
        batch = [TASK_PREFIX + text for text in texts[start : start + batch_size]]
        encoded = tokenizer(
            batch,
            truncation=True,
            max_length=MAX_SOURCE_LEN,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            output = model.model.generate(
                **encoded, num_beams=NUM_BEAMS, max_new_tokens=MAX_TARGET_LEN
            )
        titles.extend(
            text.strip()
            for text in tokenizer.batch_decode(output.cpu(), skip_special_tokens=True)
        )
    return titles


def constant_title(train: pd.DataFrame) -> str:
    """The most frequent title in `train`; ties go to the alphabetically first."""
    counts = train["title"].value_counts()
    return min(counts[counts == counts.max()].index)


def purpose_titles(frame: pd.DataFrame) -> list[str]:
    """Each row's purpose as a title: `credit_card` -> `credit card`."""
    return [label.replace("_", " ") for label in frame["label"]]


def _pairs(
    frame: pd.DataFrame, tokenizer: PreTrainedTokenizerBase, start_id: int
) -> TitlePairs:
    return TitlePairs(
        list(frame["text"]),
        list(frame["title"]),
        tokenizer,
        MAX_SOURCE_LEN,
        MAX_TARGET_LEN,
        decoder_start_id=start_id,
    )


def _loader(dataset: TitlePairs, *, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        collate_fn=dataset.collate,
        generator=torch.Generator().manual_seed(SEED) if shuffle else None,
    )


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def _write_examples(
    table: pd.DataFrame,
    test: pd.DataFrame,
    generated: Sequence[str],
    path: Path,
) -> None:
    columns = list(table.columns)
    lines = [
        "| model | " + " | ".join(columns) + " |",
        "|---|" + "---:|" * len(columns),
        *(
            f"| {name} | "
            + " | ".join(f"{row[column]:.2f}" for column in columns)
            + " |"
            for name, row in table.iterrows()
        ),
        "",
        "| description | reference | generated |",
        "|---|---|---|",
    ]
    examples = test.assign(generated=list(generated)).sample(
        min(N_EXAMPLES, len(test)), random_state=SEED
    )
    lines += [
        f"| {_cell(row.text[:160])} | {_cell(row.title)} | {_cell(row.generated)} |"
        for row in examples.itertuples()
    ]
    lines += ["", "| most frequent generated title | count |", "|---|---:|"]
    lines += [
        f"| {_cell(title)} | {count} |"
        for title, count in Counter(generated).most_common(TOP_TITLES)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def train_title_model(
    splits: dict[str, pd.DataFrame],
    model: Seq2SeqWrapper,
    tokenizer: PreTrainedTokenizerBase,
    *,
    report_dir: Path,
    track: bool,
    output: Path | None,
    settings: FineTuneSettings = TITLE_SETTINGS,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Fine-tune `model` on train pairs and score its titles on test.

    The pretrained model writes titles for a seeded sample of test before
    training; the baselines and the fine-tuned model are scored on the
    whole test split. The best validation epoch is restored first.

    Args:
        splits: `train`, `val` and `test` frames from `title_splits`.
        model: The encoder-decoder to fine-tune.
        tokenizer: Its tokenizer.
        report_dir: Where the learning curves and `title_examples.md` go.
        track: Log to the active MLflow experiment.
        output: Where the fine-tuned model and tokenizer are saved; `None`
            saves nothing.
        settings: Optimiser and stopping settings.
        device: Where to train; `select_device()` when `None`.

    Returns:
        `{"run_id", "metrics", "table", "generated", "result"}`; `table` has
        one row per entry of `ROWS`, the scores and the number of rows scored.
    """
    seed_everything(SEED)
    device = device if device is not None else select_device()
    model = model.to(device)
    start_id = model.model.config.decoder_start_token_id
    train, val, test = splits["train"], splits["val"], splits["test"]
    test_pairs = _pairs(test, tokenizer, start_id)
    references = list(test["title"])
    sample = test.sample(min(PRETRAINED_SAMPLE, len(test)), random_state=SEED)

    with (
        mlflow_run(track, TITLE_RUN_NAME) as run_id,
        tempfile.TemporaryDirectory() as tmp,
    ):
        if track:
            import mlflow

            mlflow.log_params(
                {
                    "checkpoint": TITLE_CHECKPOINT,
                    "revision": TITLE_REVISION,
                    "task_prefix": TASK_PREFIX,
                    "max_source_len": MAX_SOURCE_LEN,
                    "max_target_len": MAX_TARGET_LEN,
                    "batch_size": BATCH_SIZE,
                    "num_beams": NUM_BEAMS,
                    "pretrained_sample": len(sample),
                    **settings.params(),
                    "device": device.type,
                    "n_parameters": sum(p.numel() for p in model.parameters()),
                    "rows_train": len(train),
                    "rows_test": len(test),
                }
            )
        pretrained = generate_titles(
            model, tokenizer, list(sample["text"]), device=device, batch_size=BATCH_SIZE
        )
        result = fine_tune(
            model,
            _loader(_pairs(train, tokenizer, start_id), shuffle=True),
            _loader(_pairs(val, tokenizer, start_id), shuffle=False),
            settings,
            device=device,
            track=track,
            checkpoint_dir=Path(tmp),
        )
        tested = validate(
            model,
            _loader(test_pairs, shuffle=False),
            device,
            loss_fn=nn.CrossEntropyLoss(),
            metric=PERPLEXITY,
        )
        generated = generate_titles(
            model, tokenizer, list(test["text"]), device=device, batch_size=BATCH_SIZE
        )
        rows = {
            "t5_fine_tuned": (generation_scores(generated, references), len(test)),
            "t5_pretrained": (
                generation_scores(pretrained, list(sample["title"])),
                len(sample),
            ),
            "constant_title": (
                generation_scores([constant_title(train)] * len(test), references),
                len(test),
            ),
            "purpose_name": (
                generation_scores(purpose_titles(test), references),
                len(test),
            ),
        }
        table = pd.DataFrame(
            [{**scores, "rows": count} for scores, count in rows.values()],
            index=list(rows),
        )
        metrics = {
            f"{_METRIC_PREFIX[name]}{key}": value
            for name, (scores, _) in rows.items()
            for key, value in scores.items()
        }
        metrics.update(
            {
                "test_perplexity": tested["perplexity"],
                "best_val_perplexity": PERPLEXITY.from_loss(result.best_val_loss),
                "test_truncated_share": test_pairs.truncated_sources / len(test),
                "distinct_titles": float(len(set(generated))),
                "train_seconds": result.train_seconds,
                "best_epoch": float(result.best_epoch),
                "epochs_run": float(len(result.history)),
            }
        )
        if output is not None:
            model.model.save_pretrained(output)
            tokenizer.save_pretrained(output)

        report_dir.mkdir(parents=True, exist_ok=True)
        write_curves(result, report_dir, TITLE_RUN_NAME, track)
        examples_path = report_dir / "title_examples.md"
        _write_examples(table, test, generated, examples_path)
        if track:
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(examples_path))

    logger.info("%s:\n%s", TITLE_RUN_NAME, table.round(2).to_string())
    return {
        "run_id": run_id,
        "metrics": metrics,
        "table": table,
        "generated": generated,
        "result": result,
    }


def build_parser() -> argparse.ArgumentParser:
    """CLI for `cs-train-title`."""
    parser = argparse.ArgumentParser(
        description="Fine-tune T5-small to write loan titles from descriptions."
    )
    parser.add_argument("--data", type=Path, default=DESCRIPTIONS_PATH)
    parser.add_argument("--epochs", type=int, default=TITLE_SETTINGS.max_epochs)
    parser.add_argument("--device", default=None, help="e.g. cpu or cuda.")
    parser.add_argument(
        "--save",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=f"Save the fine-tuned model to {TITLE_OUTPUT_DIR}; --no-save skips it.",
    )
    parser.add_argument(
        "--track",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Record the run in MLflow; --no-track skips it.",
    )
    return parser


def cli() -> None:
    """Entry point for `uv run cs-train-title`."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(message)s", force=True
    )
    args = build_parser().parse_args()
    if args.track:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(TEXT_EXPERIMENT_NAME)
    model, tokenizer = load_pretrained()
    train_title_model(
        title_splits(args.data),
        model,
        tokenizer,
        report_dir=NN_REPORT_DIR,
        track=args.track,
        output=TITLE_OUTPUT_DIR if args.save else None,
        settings=FineTuneSettings(
            **{**TITLE_SETTINGS.params(), "max_epochs": args.epochs}
        ),
        device=torch.device(args.device) if args.device else None,
    )
