"""The tabular MLP: embeddings, hidden blocks and the output layer."""

from __future__ import annotations

import pytest
import torch

from nn.tabular_model import MAX_EMBEDDING_DIM, TabularMLP, embedding_dim


def _inputs(
    rows: int, cardinalities: tuple[int, ...], n_numeric: int = 5
) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    numeric = torch.randn(rows, n_numeric)
    codes = (
        torch.stack([torch.randint(0, card, (rows,)) for card in cardinalities], dim=1)
        if cardinalities
        else torch.zeros(rows, 0, dtype=torch.long)
    )
    return numeric, codes


def _model(
    cardinalities: tuple[int, ...] = (3, 59),
    hidden_sizes: tuple[int, ...] = (16, 8),
    output_dim: int = 1,
) -> TabularMLP:
    return TabularMLP(cardinalities, 5, hidden_sizes, output_dim, dropout=0.1)


@pytest.mark.parametrize("output_dim", [1, 4])
def test_output_shape_per_head(output_dim: int) -> None:
    model = _model(output_dim=output_dim)
    assert model(*_inputs(8, (3, 59))).shape == (8, output_dim)


def test_embedding_sizes_follow_the_rule() -> None:
    assert embedding_dim(3) == 2
    assert embedding_dim(59) == MAX_EMBEDDING_DIM == 16
    model = _model()
    assert [e.embedding_dim for e in model.embeddings] == [2, 16]
    assert [e.num_embeddings for e in model.embeddings] == [3, 59]


def test_unknown_code_embeds_to_zero() -> None:
    model = _model()
    numeric, codes = _inputs(8, (3, 59))
    codes[:, 0] = 0
    model(numeric, codes).sum().backward()
    first = model.embeddings[0]
    assert torch.count_nonzero(first.weight[0]) == 0
    assert torch.count_nonzero(first.weight.grad[0]) == 0


def test_more_hidden_units_more_parameters() -> None:
    def count(model: TabularMLP) -> int:
        return sum(p.numel() for p in model.parameters())

    assert count(_model(hidden_sizes=(32,))) < count(_model(hidden_sizes=(256, 128)))


def test_works_without_categorical_columns() -> None:
    model = _model(cardinalities=())
    assert model(*_inputs(4, ())).shape == (4, 1)


def test_eval_on_a_single_row() -> None:
    model = _model().eval()
    assert model(*_inputs(1, (3, 59))).shape == (1, 1)


def test_empty_hidden_sizes_rejected() -> None:
    with pytest.raises(ValueError, match="hidden_sizes"):
        _model(hidden_sizes=())
