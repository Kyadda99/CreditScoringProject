"""Fine-tuning an encoder-decoder to write loan titles, with a tiny model."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch

transformers = pytest.importorskip("transformers")

from nn.generation import FineTuneSettings  # noqa: E402
from nn.title_generation import (  # noqa: E402
    ROWS,
    TITLE_SETTINGS,
    Seq2SeqWrapper,
    TitlePairs,
    build_parser,
    constant_title,
    generate_titles,
    purpose_titles,
    shift_right,
    train_title_model,
)

Tokenizer = transformers.PreTrainedTokenizerBase
CPU = torch.device("cpu")
FAST = FineTuneSettings(learning_rate=0.05, weight_decay=0.0, max_epochs=1, patience=1)


def _model(tokenizer: Tokenizer) -> Seq2SeqWrapper:
    torch.manual_seed(0)
    config = transformers.T5Config(
        vocab_size=len(tokenizer),
        d_model=16,
        d_ff=32,
        d_kv=8,
        num_layers=1,
        num_heads=2,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        decoder_start_token_id=tokenizer.pad_token_id,
    )
    return Seq2SeqWrapper(transformers.T5ForConditionalGeneration(config))


def _splits() -> dict[str, pd.DataFrame]:
    frame = pd.DataFrame(
        {
            "text": ["i need loan to pay off my credit card debt"] * 6
            + ["my car loan"] * 3
            + ["wedding loan"] * 3,
            "label": ["debt_consolidation"] * 6 + ["car"] * 3 + ["wedding"] * 3,
            "title": ["debt consolidation"] * 6 + ["car loan"] * 3 + ["wedding"] * 3,
        }
    )
    return {"train": frame, "val": frame.iloc[::2], "test": frame.iloc[1::2]}


def test_shift_right_prepends_start_and_replaces_ignored() -> None:
    labels = torch.tensor([[5, 6, -100]])
    assert shift_right(labels, 0, 0).tolist() == [[0, 5, 6]]
    assert shift_right(torch.tensor([[5, -100, -100]]), 2, 0).tolist() == [[2, 5, 0]]


def test_collate_pads_labels_with_ignore_index(word_tokenizer: Tokenizer) -> None:
    data = TitlePairs(
        ["my car", "i need loan"],
        ["car", "debt consolidation loan"],
        word_tokenizer,
        16,
        8,
        decoder_start_id=0,
    )
    (ids, mask, decoder_ids), labels = data.collate([data[0], data[1]])
    eos = word_tokenizer.eos_token_id
    assert labels[0].tolist() == [
        word_tokenizer.convert_tokens_to_ids("car"),
        eos,
        -100,
        -100,
    ]
    assert -100 not in labels[1].tolist()
    assert decoder_ids[:, 0].tolist() == [0, 0]
    assert ids.shape == mask.shape


def test_wrapper_loss_equals_the_models_own_loss(word_tokenizer: Tokenizer) -> None:
    model = _model(word_tokenizer).eval()
    data = TitlePairs(
        ["my car", "i need loan"],
        ["car", "debt consolidation loan"],
        word_tokenizer,
        16,
        8,
        decoder_start_id=model.model.config.decoder_start_token_id,
    )
    (ids, mask, decoder_ids), labels = data.collate([data[0], data[1]])
    with torch.no_grad():
        ours = torch.nn.CrossEntropyLoss()(model(ids, mask, decoder_ids), labels)
        theirs = model.model(input_ids=ids, attention_mask=mask, labels=labels).loss
    assert ours.item() == pytest.approx(theirs.item(), rel=1e-5)


def test_dataset_counts_truncated_sources(word_tokenizer: Tokenizer) -> None:
    data = TitlePairs(
        [" ".join(["loan"] * 40), "my car"],
        ["a", "b"],
        word_tokenizer,
        8,
        8,
        decoder_start_id=0,
    )
    assert data.truncated_sources == 1
    assert len(data[0][0]) == 8


def test_constant_title_comes_from_train() -> None:
    train = pd.DataFrame({"title": ["debt consolidation"] * 3 + ["car loan"]})
    test = pd.DataFrame({"title": ["car loan"] * 10})
    assert constant_title(train) == "debt consolidation"
    assert constant_title(test) == "car loan"


def test_constant_title_breaks_ties_alphabetically() -> None:
    assert constant_title(pd.DataFrame({"title": ["b", "a", "b", "a"]})) == "a"


def test_purpose_titles_replace_underscores() -> None:
    frame = pd.DataFrame({"label": ["credit_card", "car"]})
    assert purpose_titles(frame) == ["credit card", "car"]


def test_generate_titles_keeps_order_and_length(word_tokenizer: Tokenizer) -> None:
    texts = ["my car", "wedding loan", "i need loan", "pay off", "car"]
    titles = generate_titles(
        _model(word_tokenizer), word_tokenizer, texts, device=CPU, batch_size=2
    )
    assert len(titles) == 5
    assert all(isinstance(title, str) for title in titles)


def test_train_title_model_scores_model_and_baselines(
    word_tokenizer: Tokenizer, tmp_path: Path
) -> None:
    result = train_title_model(
        _splits(),
        _model(word_tokenizer),
        word_tokenizer,
        report_dir=tmp_path,
        track=False,
        output=None,
        settings=FAST,
        device=CPU,
    )
    table = result["table"]
    assert list(table.index) == list(ROWS)
    scores = table.drop(columns="rows")
    assert ((scores >= 0) & (scores <= 100)).all().all()
    assert table.loc["constant_title", "exact_match"] == pytest.approx(100 / 2)
    metrics = result["metrics"]
    for key in (
        "test_rouge1",
        "test_bleu2",
        "baseline_constant_rouge1",
        "baseline_purpose_rouge1",
        "pretrained_rouge1",
        "test_perplexity",
        "test_truncated_share",
        "distinct_titles",
        "best_epoch",
    ):
        assert key in metrics
    assert (tmp_path / "title_examples.md").is_file()
    assert (tmp_path / "t5_title_learning_curves.png").is_file()


def test_saved_model_reloads(word_tokenizer: Tokenizer, tmp_path: Path) -> None:
    model = _model(word_tokenizer)
    train_title_model(
        _splits(),
        model,
        word_tokenizer,
        report_dir=tmp_path / "r",
        track=False,
        output=tmp_path / "m",
        settings=FAST,
        device=CPU,
    )
    reloaded = transformers.T5ForConditionalGeneration.from_pretrained(tmp_path / "m")
    ids = torch.tensor([[3, 4, 1]])
    start = torch.tensor([[0, 5]])
    model.eval()
    with torch.no_grad():
        expected = model(ids, torch.ones_like(ids), start)
        actual = Seq2SeqWrapper(reloaded).eval()(ids, torch.ones_like(ids), start)
    assert torch.allclose(expected, actual)


def test_cli_defaults() -> None:
    args = build_parser().parse_args([])
    assert args.epochs == TITLE_SETTINGS.max_epochs
    assert args.save and args.track
