"""Word tokenisation, the vocabulary and padding for the text model.

The vocabulary is stored inside the model artifact, so serving encodes text
with exactly the word-to-id mapping training used.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import Dataset

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokenize(text: str) -> list[str]:
    """Split lowercased text into words and numbers; punctuation is dropped."""
    return _TOKEN.findall(text.lower())


class Vocabulary:
    """Maps words to ids; 0 is padding and 1 every word not in the vocabulary.

    Words are numbered from 2 in order of training frequency, ties broken
    alphabetically, so building twice from the same texts gives the same ids.
    """

    PAD: int = 0
    UNK: int = 1
    _SPECIALS = 2

    def __init__(self, tokens: Sequence[str]) -> None:
        """Number `tokens` from 2 in the order given."""
        if len(set(tokens)) != len(tokens):
            raise ValueError("vocabulary contains a duplicate word")
        self._tokens = list(tokens)
        self._ids = {
            token: index for index, token in enumerate(self._tokens, self._SPECIALS)
        }

    @classmethod
    def build(cls, texts: Iterable[str], min_freq: int, max_size: int) -> Vocabulary:
        """Count words over `texts` and keep the most frequent.

        Args:
            texts: Training texts only; anything else leaks into the ids.
            min_freq: Words seen fewer times map to UNK.
            max_size: Maximum number of words, not counting PAD and UNK.

        Returns:
            The vocabulary.
        """
        counts = Counter(token for text in texts for token in tokenize(text))
        ranked = sorted(
            (item for item in counts.items() if item[1] >= min_freq),
            key=lambda item: (-item[1], item[0]),
        )
        return cls([token for token, _ in ranked[:max_size]])

    def __len__(self) -> int:
        """Number of ids, PAD and UNK included: the embedding size."""
        return len(self._tokens) + self._SPECIALS

    def encode(self, text: str, max_len: int) -> list[int]:
        """Turn text into at most `max_len` ids, keeping the start of the text.

        Text with no tokens encodes to `[UNK]` rather than an empty list: a
        packed LSTM cannot run a sequence of length zero.
        """
        if max_len < 1:
            raise ValueError(f"max_len must be at least 1, got {max_len}")
        ids = [self._ids.get(token, self.UNK) for token in tokenize(text)[:max_len]]
        return ids or [self.UNK]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible form, restored by `from_dict`."""
        return {"tokens": list(self._tokens)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Vocabulary:
        """Rebuild the vocabulary written by `to_dict`."""
        return cls(list(data["tokens"]))


def pad_batch(sequences: Sequence[Sequence[int]]) -> tuple[Tensor, Tensor]:
    """Right-pad id sequences with PAD.

    Returns:
        `(token_ids [B, T], lengths [B])`, where T is the longest sequence.
    """
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    ids = torch.full((len(sequences), int(lengths.max())), Vocabulary.PAD)
    for row, sequence in enumerate(sequences):
        ids[row, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
    return ids, lengths


class EncodedTexts(Dataset):
    """Texts encoded once up front, with their class indices."""

    def __init__(
        self,
        texts: Sequence[str],
        labels: Sequence[int],
        vocab: Vocabulary,
        max_len: int,
    ) -> None:
        """Encode every text with `vocab`, truncated to `max_len`."""
        if len(texts) != len(labels):
            raise ValueError(
                f"got {len(texts)} texts but {len(labels)} labels; need one each"
            )
        self._ids = [vocab.encode(text, max_len) for text in texts]
        self._labels = [int(label) for label in labels]

    def __len__(self) -> int:
        """Number of texts."""
        return len(self._ids)

    def __getitem__(self, index: int) -> tuple[list[int], int]:
        """Return `(token ids, class index)`."""
        return self._ids[index], self._labels[index]

    @staticmethod
    def collate(
        rows: Sequence[tuple[list[int], int]],
    ) -> tuple[tuple[Tensor, Tensor], Tensor]:
        """Build one `((token_ids, lengths), targets)` batch for `fit`."""
        ids, lengths = pad_batch([sequence for sequence, _ in rows])
        targets = torch.tensor([label for _, label in rows], dtype=torch.long)
        return (ids, lengths), targets
