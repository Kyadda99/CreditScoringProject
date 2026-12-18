"""Fine-tuning a causal language model on descriptions, with a tiny model."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest
import torch

transformers = pytest.importorskip("transformers")

from nn.generation import FineTuneSettings, distinct_n  # noqa: E402
from nn.language_model import (  # noqa: E402
    LM_SETTINGS,
    PROMPTS,
    SAMPLES_PER_PROMPT,
    CausalLMWrapper,
    LanguageModelTexts,
    build_parser,
    generate_samples,
    train_language_model,
)

Tokenizer = transformers.PreTrainedTokenizerBase
CPU = torch.device("cpu")
FAST = FineTuneSettings(learning_rate=0.05, weight_decay=0.0, max_epochs=2, patience=2)


def _model(tokenizer: transformers.PreTrainedTokenizerBase) -> CausalLMWrapper:
    torch.manual_seed(0)
    config = transformers.GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=64,
        n_embd=16,
        n_layer=1,
        n_head=2,
        bos_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    return CausalLMWrapper(transformers.GPT2LMHeadModel(config))


def _splits() -> dict[str, pd.DataFrame]:
    texts = ["i need loan to pay off my credit card debt"] * 12 + ["my car loan"] * 4
    frame = pd.DataFrame({"text": texts, "label": "x"})
    return {"train": frame, "val": frame.iloc[:6], "test": frame.iloc[6:]}


def test_collate_masks_padding_but_keeps_the_final_eos(
    word_tokenizer: Tokenizer,
) -> None:
    word_tokenizer.pad_token = word_tokenizer.eos_token
    data = LanguageModelTexts(["my car", "i need loan to pay"], word_tokenizer, 16)
    (ids, mask), targets = data.collate([data[0], data[1]])
    eos = word_tokenizer.eos_token_id
    my, car = word_tokenizer.convert_tokens_to_ids(["my", "car"])
    assert targets[0].tolist() == [my, car, eos] + [-100] * 3
    assert -100 not in targets[1].tolist()
    assert targets[1].tolist()[-1] == eos
    assert mask[0].tolist() == [1, 1, 1, 1, 0, 0, 0]


def test_every_text_starts_with_eos_so_its_first_word_is_a_target(
    word_tokenizer: Tokenizer,
) -> None:
    data = LanguageModelTexts(["my car"], word_tokenizer, 16)
    eos = word_tokenizer.eos_token_id
    assert data[0] == [eos, *word_tokenizer.convert_tokens_to_ids(["my", "car"]), eos]


def test_dataset_truncates_and_still_ends_with_eos(word_tokenizer: Tokenizer) -> None:
    data = LanguageModelTexts([" ".join(["loan"] * 40), "my car"], word_tokenizer, 8)
    eos = word_tokenizer.eos_token_id
    assert len(data[0]) == 8
    assert data[0][0] == eos and data[0][-1] == eos
    assert data.truncated == 1
    assert len(data[1]) == 4


def test_wrapper_returns_vocab_by_length_logits(word_tokenizer: Tokenizer) -> None:
    model = _model(word_tokenizer)
    ids = torch.tensor([[3, 4, 5, 1], [3, 4, 1, 0]])
    logits = model(ids, (ids != 0).long())
    assert logits.shape == (2, len(word_tokenizer), 3)


def test_wrapper_loss_equals_the_models_own_next_token_loss(
    word_tokenizer: Tokenizer,
) -> None:
    word_tokenizer.pad_token = word_tokenizer.eos_token
    model = _model(word_tokenizer).eval()
    data = LanguageModelTexts(["my car", "i need loan to pay"], word_tokenizer, 16)
    (ids, mask), targets = data.collate([data[0], data[1]])
    with torch.no_grad():
        ours = torch.nn.CrossEntropyLoss()(model(ids, mask), targets)
        theirs = model.model(
            input_ids=ids, attention_mask=mask, labels=ids.masked_fill(mask == 0, -100)
        ).loss
    assert ours.item() == pytest.approx(theirs.item(), rel=1e-5)


def test_train_language_model_reports_both_perplexities(
    word_tokenizer: Tokenizer, tmp_path: Path
) -> None:
    result = train_language_model(
        _splits(),
        _model(word_tokenizer),
        word_tokenizer,
        report_dir=tmp_path,
        track=False,
        output=None,
        settings=FAST,
        device=CPU,
    )
    metrics = result["metrics"]
    for key in (
        "test_perplexity_pretrained",
        "test_perplexity",
        "best_val_perplexity",
        "test_truncated_share",
        "distinct2_greedy",
        "distinct2_sampled",
        "distinct2_test_texts",
        "train_seconds",
        "best_epoch",
        "epochs_run",
    ):
        assert key in metrics
    assert math.isfinite(metrics["test_perplexity"])
    assert metrics["test_perplexity"] < metrics["test_perplexity_pretrained"]
    assert len(result["samples"]) == len(PROMPTS) * (1 + SAMPLES_PER_PROMPT)
    assert (tmp_path / "lm_samples.md").is_file()
    assert (tmp_path / "distilgpt2_lm_learning_curves.png").is_file()


def test_generate_samples_is_reproducible(word_tokenizer: Tokenizer) -> None:
    model = _model(word_tokenizer)
    first = generate_samples(model, word_tokenizer, ["my car"], device=CPU)
    second = generate_samples(model, word_tokenizer, ["my car"], device=CPU)
    assert first == second
    assert [row["decoding"] for row in first] == ["greedy"] + [
        "top_p"
    ] * SAMPLES_PER_PROMPT


def test_samples_of_repeated_prompts_differ(word_tokenizer: Tokenizer) -> None:
    rows = generate_samples(
        _model(word_tokenizer), word_tokenizer, ["my car", "my car"], device=CPU
    )
    sampled = [row["text"] for row in rows if row["decoding"] == "top_p"]
    first, second = sampled[:SAMPLES_PER_PROMPT], sampled[SAMPLES_PER_PROMPT:]
    assert first != second


def test_samples_keep_the_continuation_apart_from_the_prompt(
    word_tokenizer: Tokenizer,
) -> None:
    rows = generate_samples(
        _model(word_tokenizer), word_tokenizer, ["my car"], device=CPU
    )
    for row in rows:
        assert row["text"] == f"my car {row['continuation']}".strip()


def test_distinct_metrics_are_per_text_means_over_continuations(
    word_tokenizer: Tokenizer, tmp_path: Path
) -> None:
    result = train_language_model(
        _splits(),
        _model(word_tokenizer),
        word_tokenizer,
        report_dir=tmp_path,
        track=False,
        output=None,
        settings=FAST,
        device=CPU,
    )
    sampled = [
        row["continuation"] for row in result["samples"] if row["decoding"] == "top_p"
    ]
    scored = [distinct_n([text]) for text in sampled if len(text.split()) > 1]
    expected = sum(scored) / len(scored) if scored else 0.0
    assert result["metrics"]["distinct2_sampled"] == pytest.approx(expected)


def test_empty_prompt_starts_from_eos(word_tokenizer: Tokenizer) -> None:
    rows = generate_samples(_model(word_tokenizer), word_tokenizer, [""], device=CPU)
    assert {row["prompt"] for row in rows} == {""}


def test_saved_model_reloads_with_the_same_logits(
    word_tokenizer: Tokenizer, tmp_path: Path
) -> None:
    model = _model(word_tokenizer)
    train_language_model(
        _splits(),
        model,
        word_tokenizer,
        report_dir=tmp_path / "r",
        track=False,
        output=tmp_path / "m",
        settings=FAST,
        device=CPU,
    )
    reloaded = transformers.GPT2LMHeadModel.from_pretrained(tmp_path / "m")
    ids = torch.tensor([[3, 4, 5]])
    mask = torch.ones_like(ids)
    model.eval()
    with torch.no_grad():
        expected = model(ids, mask)
        actual = CausalLMWrapper(reloaded).eval()(ids, mask)
    assert torch.allclose(expected, actual)


def test_cli_defaults() -> None:
    args = build_parser().parse_args([])
    assert args.epochs == LM_SETTINGS.max_epochs
    assert args.save and args.track
