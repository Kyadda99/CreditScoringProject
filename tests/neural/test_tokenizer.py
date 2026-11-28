"""Tokenisation, the vocabulary and batch padding."""

from __future__ import annotations

import json

import pytest
import torch

from nn.tokenizer import EncodedTexts, Vocabulary, pad_batch, tokenize

CORPUS = [
    "pay off my credit card",
    "credit card debt",
    "consolidate credit card debt",
    "new car",
]


def test_tokenize_splits_words_and_lowercases() -> None:
    assert tokenize("Pay off my Credit-Card, now!") == [
        "pay",
        "off",
        "my",
        "credit",
        "card",
        "now",
    ]


def test_tokenize_keeps_numbers_and_contractions() -> None:
    assert tokenize("I've got $5,000 at 18%") == ["i've", "got", "5", "000", "at", "18"]


def test_special_ids() -> None:
    vocab = Vocabulary.build(CORPUS, min_freq=1, max_size=100)
    assert Vocabulary.PAD == 0
    assert Vocabulary.UNK == 1
    assert vocab.encode("credit", max_len=5) != [Vocabulary.PAD]


def test_words_are_ordered_by_frequency_then_alphabetically() -> None:
    vocab = Vocabulary.build(CORPUS, min_freq=1, max_size=100)
    # credit and card tie on 3; "card" sorts first.
    assert vocab.encode("credit card debt", max_len=10) == [3, 2, 4]
    assert len(vocab) == 2 + 9


def test_min_freq_drops_rare_words() -> None:
    vocab = Vocabulary.build(CORPUS, min_freq=2, max_size=100)
    assert len(vocab) == 2 + 3
    assert vocab.encode("new car", max_len=5) == [Vocabulary.UNK, Vocabulary.UNK]


def test_max_size_counts_words_without_the_special_tokens() -> None:
    vocab = Vocabulary.build(CORPUS, min_freq=1, max_size=2)
    assert len(vocab) == 4
    assert vocab.encode("credit card debt", max_len=5) == [3, 2, Vocabulary.UNK]


def test_unseen_token_maps_to_unk() -> None:
    vocab = Vocabulary.build(CORPUS, min_freq=1, max_size=100)
    assert vocab.encode("credit zebra", max_len=5) == [3, Vocabulary.UNK]


def test_encode_truncates_to_max_len_keeping_the_start() -> None:
    vocab = Vocabulary.build(CORPUS, min_freq=1, max_size=100)
    assert vocab.encode("credit card debt credit card", max_len=3) == [3, 2, 4]


@pytest.mark.parametrize("text", ["", "   ", "!!! ...", "\n\t"])
def test_text_without_tokens_encodes_to_a_single_unk(text: str) -> None:
    vocab = Vocabulary.build(CORPUS, min_freq=1, max_size=100)
    assert vocab.encode(text, max_len=5) == [Vocabulary.UNK]


def test_max_len_must_be_positive() -> None:
    vocab = Vocabulary.build(CORPUS, min_freq=1, max_size=100)
    with pytest.raises(ValueError, match="max_len"):
        vocab.encode("credit", max_len=0)


def test_dict_round_trip_is_json_and_encodes_identically() -> None:
    vocab = Vocabulary.build(CORPUS, min_freq=1, max_size=100)
    restored = Vocabulary.from_dict(json.loads(json.dumps(vocab.to_dict())))
    assert len(restored) == len(vocab)
    for text in [*CORPUS, "unseen words here", ""]:
        assert restored.encode(text, max_len=8) == vocab.encode(text, max_len=8)


def test_from_dict_rejects_a_duplicated_word() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        Vocabulary.from_dict({"tokens": ["credit", "credit"]})


def test_pad_batch_pads_with_pad_and_reports_lengths() -> None:
    ids, lengths = pad_batch([[5, 6, 7], [8], [9, 10]])
    assert ids.tolist() == [[5, 6, 7], [8, 0, 0], [9, 10, 0]]
    assert lengths.tolist() == [3, 1, 2]
    assert ids.dtype == torch.long
    assert lengths.dtype == torch.long


def test_encoded_texts_collate_into_model_inputs_and_targets() -> None:
    vocab = Vocabulary.build(CORPUS, min_freq=1, max_size=100)
    dataset = EncodedTexts(CORPUS, [0, 0, 0, 1], vocab, max_len=4)
    assert len(dataset) == 4
    (ids, lengths), targets = EncodedTexts.collate([dataset[0], dataset[3]])
    assert ids.shape == (2, 4)
    assert lengths.tolist() == [4, 2]
    assert targets.tolist() == [0, 1]


def test_encoded_texts_requires_one_label_per_text() -> None:
    vocab = Vocabulary.build(CORPUS, min_freq=1, max_size=100)
    with pytest.raises(ValueError, match="labels"):
        EncodedTexts(CORPUS, [0], vocab, max_len=4)
