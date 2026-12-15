"""The LSTM text classifier."""

from __future__ import annotations

import warnings

import pytest
import torch

from nn.text_model import TextLSTMClassifier
from nn.tokenizer import pad_batch


def _model(*, bidirectional: bool = True, num_layers: int = 1) -> TextLSTMClassifier:
    torch.manual_seed(0)
    model = TextLSTMClassifier(
        vocab_size=30,
        embed_dim=8,
        hidden_dim=6,
        num_classes=4,
        dropout=0.5,
        bidirectional=bidirectional,
        num_layers=num_layers,
    )
    return model.eval()


@pytest.mark.parametrize("bidirectional", [True, False])
def test_output_shape_for_a_padded_batch_of_mixed_lengths(
    bidirectional: bool,
) -> None:
    ids, lengths = pad_batch([[2, 3, 4, 5, 6], [7], [8, 9, 10]])
    logits = _model(bidirectional=bidirectional)(ids, lengths)
    assert logits.shape == (3, 4)


@pytest.mark.parametrize("num_layers", [1, 2])
@pytest.mark.parametrize("bidirectional", [True, False])
def test_padding_does_not_change_a_sequences_logits(
    bidirectional: bool, num_layers: int
) -> None:
    model = _model(bidirectional=bidirectional, num_layers=num_layers)
    alone_ids, alone_lengths = pad_batch([[4, 5, 6]])
    batch_ids, batch_lengths = pad_batch([[4, 5, 6], [7, 8, 9, 10, 11, 12, 13]])
    assert batch_ids.shape[1] > alone_ids.shape[1]
    with torch.no_grad():
        alone = model(alone_ids, alone_lengths)[0]
        batched = model(batch_ids, batch_lengths)[0]
    torch.testing.assert_close(alone, batched)


def test_extra_padding_columns_do_not_change_logits() -> None:
    model = _model()
    ids, lengths = pad_batch([[4, 5, 6], [7, 8]])
    wider = torch.cat([ids, torch.zeros(2, 4, dtype=torch.long)], dim=1)
    with torch.no_grad():
        torch.testing.assert_close(model(ids, lengths), model(wider, lengths))


def test_unsorted_lengths_keep_the_batch_order() -> None:
    model = _model()
    first, second = [2, 3], [4, 5, 6, 7]
    with torch.no_grad():
        forward = model(*pad_batch([first, second]))
        reverse = model(*pad_batch([second, first]))
    torch.testing.assert_close(forward, reverse.flip(0))


def test_padding_embedding_is_zero() -> None:
    assert torch.count_nonzero(_model().embedding.weight[0]) == 0


def test_dropout_is_active_only_in_training_mode() -> None:
    model = _model()
    ids, lengths = pad_batch([[2, 3, 4, 5]])
    with torch.no_grad():
        assert torch.equal(model(ids, lengths), model(ids, lengths))
        model.train()
        torch.manual_seed(1)
        first = model(ids, lengths)
        torch.manual_seed(2)
        second = model(ids, lengths)
    assert not torch.equal(first, second)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_lengths_on_the_gpu_are_accepted() -> None:
    """Packing needs lengths on the CPU; batches arrive with them on the GPU."""
    cuda = torch.device("cuda")
    model = _model().to(cuda)
    ids, lengths = pad_batch([[2, 3], [4]])
    assert model(ids.to(cuda), lengths.to(cuda)).shape == (2, 4)


def test_gradients_reach_the_embedding() -> None:
    model = _model().train()
    ids, lengths = pad_batch([[2, 3, 4], [5]])
    model(ids, lengths).sum().backward()
    assert model.embedding.weight.grad is not None
    assert torch.count_nonzero(model.embedding.weight.grad[2]) > 0


def test_two_layer_lstm_has_dropout_between_layers() -> None:
    model = TextLSTMClassifier(
        vocab_size=30,
        embed_dim=8,
        hidden_dim=6,
        num_classes=4,
        dropout=0.3,
        num_layers=2,
    ).eval()
    assert model.lstm.num_layers == 2
    assert model.lstm.dropout == 0.3
    ids, lengths = pad_batch([[2, 3, 4], [5]])
    assert model(ids, lengths).shape == (2, 4)


def test_one_layer_lstm_has_no_inter_layer_dropout() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = TextLSTMClassifier(
            vocab_size=30, embed_dim=8, hidden_dim=6, num_classes=4, dropout=0.3
        )
    assert model.lstm.num_layers == 1
    assert model.lstm.dropout == 0.0


@pytest.mark.parametrize("bidirectional", [True, False])
def test_two_layer_features_come_from_the_top_layer(bidirectional: bool) -> None:
    model = _model(bidirectional=bidirectional, num_layers=2).train()
    ids = torch.tensor([[2, 3, 4], [5, 6, 0]])
    model(ids, torch.tensor([3, 2])).sum().backward()
    assert torch.count_nonzero(model.lstm.weight_hh_l1.grad) > 0
