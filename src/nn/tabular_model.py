"""Multilayer perceptron over numeric columns and embedded categories."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

MAX_EMBEDDING_DIM = 16
"""Cap on a category's vector size; the widest column here has 58 levels."""


def embedding_dim(cardinality: int) -> int:
    """Return the embedding size for a column with `cardinality` codes."""
    return min(MAX_EMBEDDING_DIM, (cardinality + 1) // 2)


class TabularMLP(nn.Module):
    """Embeddings + numbers -> [Linear -> BatchNorm -> ReLU -> Dropout]* -> Linear.

    Each categorical column has its own embedding; code 0 (a level not seen in
    training) is the padding row, a zero vector that never trains. The output
    layer has no activation: the loss chosen for the task interprets it as a
    logit, class logits or a standardised value.
    """

    def __init__(
        self,
        cardinalities: Sequence[int],
        n_numeric: int,
        hidden_sizes: Sequence[int],
        output_dim: int,
        dropout: float,
    ) -> None:
        """Build the layers.

        Args:
            cardinalities: Codes per categorical column, including code 0.
            n_numeric: Width of the numeric matrix.
            hidden_sizes: Units per hidden layer, first to last.
            output_dim: 1 for binary and regression, the class count otherwise.
            dropout: Dropout rate after every hidden layer.

        Raises:
            ValueError: When `hidden_sizes` is empty.
        """
        super().__init__()
        if not hidden_sizes:
            raise ValueError("hidden_sizes needs at least one layer")
        self.embeddings = nn.ModuleList(
            nn.Embedding(card, embedding_dim(card), padding_idx=0)
            for card in cardinalities
        )
        width = n_numeric + sum(e.embedding_dim for e in self.embeddings)
        blocks: list[nn.Module] = []
        for units in hidden_sizes:
            blocks += [
                nn.Linear(width, units),
                nn.BatchNorm1d(units),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            width = units
        self.hidden = nn.Sequential(*blocks)
        self.head = nn.Linear(width, output_dim)

    def forward(self, numeric: Tensor, codes: Tensor) -> Tensor:
        """Map `[B, F]` numbers and `[B, C]` codes to `[B, output_dim]`."""
        embedded = [emb(codes[:, i]) for i, emb in enumerate(self.embeddings)]
        features = torch.cat([numeric, *embedded], dim=1)
        return self.head(self.hidden(features))
