"""LSTM classifier over word embeddings."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence

from nn.tokenizer import Vocabulary


class TextLSTMClassifier(nn.Module):
    """Embedding -> (bi)LSTM -> dropout -> linear.

    The sequence is packed with its true lengths, so the LSTM never reads the
    padding: the final state of each direction comes from the sequence's own
    last word, and a text's logits do not depend on the batch it is in.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float,
        bidirectional: bool = True,
    ) -> None:
        """Build the layers; `vocab_size` includes the PAD and UNK ids."""
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=Vocabulary.PAD)
        self.embed_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, batch_first=True, bidirectional=bidirectional
        )
        directions = 2 if bidirectional else 1
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim * directions, num_classes)

    def forward(self, token_ids: Tensor, lengths: Tensor) -> Tensor:
        """Map `[B, T]` token ids and `[B]` lengths to `[B, C]` logits."""
        embedded = self.embed_dropout(self.embedding(token_ids))
        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)
        # hidden is [directions, B, H]; join the last forward and backward states.
        features = torch.cat(list(hidden), dim=1)
        return self.head(self.dropout(features))
