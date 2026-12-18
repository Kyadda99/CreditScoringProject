"""Shared fine-tuning tail and the text-generation metrics."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

pytest.importorskip("sacrebleu")

from nn.generation import (  # noqa: E402
    FineTuneSettings,
    distinct_n,
    fine_tune,
    generation_scores,
    write_curves,
)

CPU = torch.device("cpu")


def test_distinct_n_counts_unique_bigrams() -> None:
    assert distinct_n(["a b a b"]) == pytest.approx(2 / 3)
    assert distinct_n(["a"]) == 0.0


def test_generation_scores_of_identical_texts_are_perfect() -> None:
    texts = ["pay off cards", "new car loan"]
    scores = generation_scores(texts, texts)
    for name in ("rouge1", "rouge2", "rougeL", "bleu2", "exact_match"):
        assert scores[name] == pytest.approx(100.0)


def test_generation_scores_handle_empty_predictions() -> None:
    scores = generation_scores(
        ["", "debt consolidation"], ["credit card", "debt consolidation"]
    )
    assert scores["exact_match"] == 50.0
    assert 0.0 < scores["rouge1"] < 100.0


def test_generation_scores_reject_unequal_lengths() -> None:
    with pytest.raises(ValueError):
        generation_scores(["a"], ["a", "b"])


class _TinyLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.embed = nn.Embedding(5, 5)

    def forward(self, ids: Tensor) -> Tensor:
        return self.embed(ids).transpose(1, 2)


def _loader() -> DataLoader:
    ids = torch.tensor([[1, 2, 3, 4]] * 8)
    targets = torch.tensor([[2, 3, 4, -100]] * 8)
    return DataLoader(TensorDataset(ids, targets), batch_size=4)


def test_fine_tune_restores_the_best_epoch_and_logs_perplexity(tmp_path: Path) -> None:
    settings = FineTuneSettings(
        learning_rate=0.5, weight_decay=0.0, max_epochs=3, patience=3
    )
    result = fine_tune(
        _TinyLM(),
        _loader(),
        _loader(),
        settings,
        device=CPU,
        track=False,
        checkpoint_dir=tmp_path,
    )
    assert [r.metric_name for r in result.history] == ["perplexity"] * 3
    best = min(result.history, key=lambda r: r.val_loss)
    assert result.best_epoch == best.epoch
    assert result.best_val_loss == pytest.approx(best.val_loss)
    assert result.train_seconds > 0


def test_fine_tune_settings_params_are_loggable() -> None:
    settings = FineTuneSettings(
        learning_rate=1e-4, weight_decay=0.01, max_epochs=2, patience=1
    )
    assert settings.params() == {
        "learning_rate": 1e-4,
        "weight_decay": 0.01,
        "max_epochs": 2,
        "patience": 1,
        "clip_norm": 1.0,
    }


def test_write_curves_writes_the_named_png(tmp_path: Path) -> None:
    settings = FineTuneSettings(
        learning_rate=0.5, weight_decay=0.0, max_epochs=1, patience=1
    )
    result = fine_tune(
        _TinyLM(),
        _loader(),
        _loader(),
        settings,
        device=CPU,
        track=False,
        checkpoint_dir=tmp_path,
    )
    path = write_curves(result, tmp_path / "reports", "toy", track=False)
    assert path == tmp_path / "reports" / "toy_learning_curves.png"
    assert path.is_file()
