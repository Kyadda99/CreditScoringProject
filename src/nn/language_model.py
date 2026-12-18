"""Fine-tune DistilGPT-2 on loan descriptions: a decoder-only language model.

The model learns to continue a description word piece by word piece. It is
scored by perplexity on the test descriptions, before and after fine-tuning,
and by samples from fixed prompts under greedy and nucleus decoding. Offline
only: nothing here is served.

Usage:
    uv run cs-train-lm
"""

from __future__ import annotations

import argparse
import logging
import random
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from config import DESCRIPTIONS_PATH, MLFLOW_TRACKING_URI, NN_MODEL_DIR, NN_REPORT_DIR
from nn.device import SEED, seed_everything, select_device
from nn.generation import (
    FineTuneSettings,
    distinct_n,
    fine_tune,
    write_curves,
)
from nn.hf_models import load_model, load_tokenizer
from nn.text_data import load_descriptions, split_frame
from nn.text_training import TEXT_EXPERIMENT_NAME
from nn.training import PERPLEXITY, mlflow_run, validate

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

LM_CHECKPOINT = "distilbert/distilgpt2"
LM_REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"
# GPT-2 tokens including the end-of-text token at each end; cuts about 6% of texts.
MAX_LEN = 128
# Peak 3.8 GB on the 8 GB GPU at MAX_LEN.
BATCH_SIZE = 16
# Usual fine-tuning rate for GPT-2 sized models; a pretrained model needs a
# few passes only, and one epoch without improvement stops it.
LM_SETTINGS = FineTuneSettings(
    learning_rate=5e-5, weight_decay=0.01, max_epochs=3, patience=1
)
# Openings borrowers often write; the empty prompt starts a text from nothing.
PROMPTS = (
    "i am requesting this loan to",
    "my credit cards",
    "this loan will help me",
    "",
)
SAMPLES_PER_PROMPT = 5
# Nucleus sampling: draw from the smallest set of tokens holding 90% of the
# probability, sharpened slightly by a temperature below 1.
TOP_P = 0.9
TEMPERATURE = 0.8
MAX_NEW_TOKENS = 40
LM_RUN_NAME = "distilgpt2_lm"
LM_OUTPUT_DIR = NN_MODEL_DIR / "distilgpt2"


class LanguageModelTexts(Dataset):
    """Texts tokenised once, each within `max_len` tokens and wrapped in EOS.

    GPT-2 marks both ends of a document with its one special token. The
    leading EOS makes a text's first word a prediction target, so the model
    learns how a description starts, which the empty prompt relies on.
    """

    def __init__(
        self,
        texts: Sequence[str],
        tokenizer: PreTrainedTokenizerBase,
        max_len: int,
    ) -> None:
        """Tokenise `texts`, keep at most `max_len - 2` tokens, add EOS at both ends."""
        encoded = tokenizer(list(texts), add_special_tokens=False)["input_ids"]
        self.truncated = sum(len(ids) > max_len - 2 for ids in encoded)
        eos = tokenizer.eos_token_id
        self._ids = [[eos, *ids[: max_len - 2], eos] for ids in encoded]
        self.pad_id = tokenizer.pad_token_id

    def __len__(self) -> int:
        """Number of texts."""
        return len(self._ids)

    def __getitem__(self, index: int) -> list[int]:
        """Return the token ids of one text."""
        return self._ids[index]

    def collate(
        self, batch: Sequence[list[int]]
    ) -> tuple[tuple[Tensor, Tensor], Tensor]:
        """Right-pad a batch; targets are the next tokens, -100 under padding.

        Padding uses the pad id, which for GPT-2 is the EOS id, so targets are
        masked by the attention mask, not by id: each text's own EOS stays a
        target.
        """
        width = max(len(ids) for ids in batch)
        input_ids = torch.full((len(batch), width), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for row, ids in enumerate(batch):
            input_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            mask[row, : len(ids)] = 1
        targets = input_ids[:, 1:].masked_fill(mask[:, 1:] == 0, -100)
        return (input_ids, mask), targets


class CausalLMWrapper(nn.Module):
    """A Hugging Face causal LM returning next-token logits for `fit`."""

    def __init__(self, model: nn.Module) -> None:
        """Wrap a `...ForCausalLM` model."""
        super().__init__()
        self.model = model

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """Return logits `(batch, vocab, length - 1)` for positions 1..length-1."""
        logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
        return logits[:, :-1].transpose(1, 2)


def load_pretrained() -> tuple[CausalLMWrapper, PreTrainedTokenizerBase]:
    """Download DistilGPT-2; its tokenizer pads with the EOS token."""
    from transformers import AutoModelForCausalLM

    model = load_model(AutoModelForCausalLM, LM_CHECKPOINT, LM_REVISION)
    tokenizer = load_tokenizer(LM_CHECKPOINT, LM_REVISION)
    tokenizer.pad_token = tokenizer.eos_token
    return CausalLMWrapper(model), tokenizer


def _loader(
    texts: Sequence[str], tokenizer: PreTrainedTokenizerBase, *, shuffle: bool
) -> DataLoader:
    dataset = LanguageModelTexts(texts, tokenizer, MAX_LEN)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        collate_fn=dataset.collate,
        generator=torch.Generator().manual_seed(SEED) if shuffle else None,
    )


def generate_samples(
    model: CausalLMWrapper,
    tokenizer: PreTrainedTokenizerBase,
    prompts: Sequence[str],
    *,
    device: torch.device,
) -> list[dict[str, str]]:
    """Continue each prompt once greedily and `SAMPLES_PER_PROMPT` times by sampling.

    Every prompt follows an EOS token, as every training text does, so the
    empty prompt starts a new description. The seed is set once per call, so
    the same model gives the same samples and prompts draw different ones.

    Returns:
        Rows `{"prompt", "decoding", "continuation", "text"}`; `continuation`
        holds the generated tokens only, `text` the prompt followed by them.
    """
    model.eval()
    seed_everything(SEED)
    rows: list[dict[str, str]] = []
    for prompt in prompts:
        ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        input_ids = torch.tensor([[tokenizer.eos_token_id, *ids]], device=device)
        common = {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "max_new_tokens": MAX_NEW_TOKENS,
            "pad_token_id": tokenizer.pad_token_id,
        }
        with torch.no_grad():
            greedy = model.model.generate(**common, do_sample=False)
            sampled = model.model.generate(
                **common,
                do_sample=True,
                top_p=TOP_P,
                temperature=TEMPERATURE,
                num_return_sequences=SAMPLES_PER_PROMPT,
            )
        new_tokens = [
            output[:, input_ids.shape[1] :].cpu() for output in (greedy, sampled)
        ]
        decoded = [
            text.strip()
            for output in new_tokens
            for text in tokenizer.batch_decode(output, skip_special_tokens=True)
        ]
        for index, continuation in enumerate(decoded):
            rows.append(
                {
                    "prompt": prompt,
                    "decoding": "greedy" if index == 0 else "top_p",
                    "continuation": continuation,
                    "text": f"{prompt} {continuation}".strip(),
                }
            )
    return rows


def _mean_distinct2(texts: Sequence[str]) -> float:
    scores = [distinct_n([text]) for text in texts if len(text.split()) > 1]
    return sum(scores) / len(scores) if scores else 0.0


def sample_metrics(
    samples: Sequence[dict[str, str]], test_texts: Sequence[str]
) -> dict[str, float]:
    """Mean distinct-2 per text of the greedy and sampled continuations.

    The reference draws as many test texts as there are sampled
    continuations and cuts each to the word count of one of them, since
    distinct-2 falls as a text grows. Prompts are left out: they repeat by
    construction.
    """
    sampled = [row["continuation"] for row in samples if row["decoding"] == "top_p"]
    greedy = [row["continuation"] for row in samples if row["decoding"] == "greedy"]
    drawn = random.Random(SEED).sample(
        list(test_texts), min(len(sampled), len(test_texts))
    )
    reference = [
        " ".join(text.split()[: len(cut.split())])
        for text, cut in zip(drawn, sampled, strict=False)
    ]
    return {
        "distinct2_greedy": _mean_distinct2(greedy),
        "distinct2_sampled": _mean_distinct2(sampled),
        "distinct2_test_texts": _mean_distinct2(reference),
    }


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _write_samples(
    rows: Sequence[dict[str, str]], metrics: dict[str, float], path: Path
) -> None:
    lines = [
        "| prompt | decoding | text |",
        "|---|---|---|",
        *(
            f"| {_cell(row['prompt'])} | {row['decoding']} | {_cell(row['text'])} |"
            for row in rows
        ),
        "",
        "within-text distinct-2, mean per continuation: greedy {distinct2_greedy:.3f}, "
        "top-p {distinct2_sampled:.3f}, test texts {distinct2_test_texts:.3f}".format(
            **metrics
        ),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def train_language_model(
    splits: dict[str, pd.DataFrame],
    model: CausalLMWrapper,
    tokenizer: PreTrainedTokenizerBase,
    *,
    report_dir: Path,
    track: bool,
    output: Path | None,
    settings: FineTuneSettings = LM_SETTINGS,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Measure test perplexity, fine-tune on train texts, measure it again.

    Validation perplexity drives early stopping; the best epoch is restored
    before the test split is read and the samples are drawn.

    Args:
        splits: `train`, `val` and `test` frames with a `text` column.
        model: The language model to fine-tune.
        tokenizer: Its tokenizer, with a pad token set.
        report_dir: Where the learning curves and `lm_samples.md` are written.
        track: Log to the active MLflow experiment.
        output: Where the fine-tuned model and tokenizer are saved; `None`
            saves nothing.
        settings: Optimiser and stopping settings.
        device: Where to train; `select_device()` when `None`.

    Returns:
        `{"run_id", "metrics", "samples", "result"}`.
    """
    seed_everything(SEED)
    device = device if device is not None else select_device()
    model = model.to(device)
    train_loader = _loader(list(splits["train"]["text"]), tokenizer, shuffle=True)
    val_loader = _loader(list(splits["val"]["text"]), tokenizer, shuffle=False)
    test_loader = _loader(list(splits["test"]["text"]), tokenizer, shuffle=False)
    loss_fn = nn.CrossEntropyLoss()

    with mlflow_run(track, LM_RUN_NAME) as run_id, tempfile.TemporaryDirectory() as tmp:
        if track:
            import mlflow

            mlflow.log_params(
                {
                    "checkpoint": LM_CHECKPOINT,
                    "revision": LM_REVISION,
                    "max_len": MAX_LEN,
                    "batch_size": BATCH_SIZE,
                    "top_p": TOP_P,
                    "temperature": TEMPERATURE,
                    "max_new_tokens": MAX_NEW_TOKENS,
                    "samples_per_prompt": SAMPLES_PER_PROMPT,
                    **settings.params(),
                    "device": device.type,
                    "n_parameters": sum(p.numel() for p in model.parameters()),
                    "rows_train": len(splits["train"]),
                    "rows_test": len(splits["test"]),
                }
            )
        pretrained = validate(
            model, test_loader, device, loss_fn=loss_fn, metric=PERPLEXITY
        )
        result = fine_tune(
            model,
            train_loader,
            val_loader,
            settings,
            device=device,
            track=track,
            checkpoint_dir=Path(tmp),
        )
        tested = validate(
            model, test_loader, device, loss_fn=loss_fn, metric=PERPLEXITY
        )
        samples = generate_samples(model, tokenizer, PROMPTS, device=device)
        test_texts = list(splits["test"]["text"])
        metrics = {
            "test_perplexity_pretrained": pretrained["perplexity"],
            "test_perplexity": tested["perplexity"],
            "best_val_perplexity": PERPLEXITY.from_loss(result.best_val_loss),
            "test_truncated_share": test_loader.dataset.truncated / len(test_texts),
            **sample_metrics(samples, test_texts),
            "train_seconds": result.train_seconds,
            "best_epoch": float(result.best_epoch),
            "epochs_run": float(len(result.history)),
        }
        if output is not None:
            model.model.save_pretrained(output)
            tokenizer.save_pretrained(output)

        report_dir.mkdir(parents=True, exist_ok=True)
        write_curves(result, report_dir, LM_RUN_NAME, track)
        samples_path = report_dir / "lm_samples.md"
        _write_samples(samples, metrics, samples_path)
        if track:
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(samples_path))

    logger.info("%s: %s", LM_RUN_NAME, metrics)
    return {"run_id": run_id, "metrics": metrics, "samples": samples, "result": result}


def build_parser() -> argparse.ArgumentParser:
    """CLI for `cs-train-lm`."""
    parser = argparse.ArgumentParser(
        description="Fine-tune DistilGPT-2 on the loan descriptions."
    )
    parser.add_argument("--data", type=Path, default=DESCRIPTIONS_PATH)
    parser.add_argument("--epochs", type=int, default=LM_SETTINGS.max_epochs)
    parser.add_argument("--device", default=None, help="e.g. cpu or cuda.")
    parser.add_argument(
        "--save",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=f"Save the fine-tuned model to {LM_OUTPUT_DIR}; --no-save skips it.",
    )
    parser.add_argument(
        "--track",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Record the run in MLflow; --no-track skips it.",
    )
    return parser


def cli() -> None:
    """Entry point for `uv run cs-train-lm`."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(message)s", force=True
    )
    args = build_parser().parse_args()
    if args.track:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(TEXT_EXPERIMENT_NAME)
    model, tokenizer = load_pretrained()
    train_language_model(
        split_frame(load_descriptions(args.data)),
        model,
        tokenizer,
        report_dir=NN_REPORT_DIR,
        track=args.track,
        output=LM_OUTPUT_DIR if args.save else None,
        settings=FineTuneSettings(
            **{**LM_SETTINGS.params(), "max_epochs": args.epochs}
        ),
        device=torch.device(args.device) if args.device else None,
    )
