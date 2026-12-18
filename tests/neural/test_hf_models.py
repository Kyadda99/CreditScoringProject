"""Loading pretrained Hugging Face models with a pinned revision."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("transformers")

from nn.device import SEED  # noqa: E402
from nn.hf_models import load_model  # noqa: E402


class _FakeAuto:
    calls: list[dict[str, object]] = []

    @classmethod
    def from_pretrained(cls, checkpoint: str, **kwargs: object) -> torch.nn.Module:
        cls.calls.append(
            {"checkpoint": checkpoint, "seed": torch.initial_seed(), **kwargs}
        )
        return torch.nn.Linear(1, 1)


def test_load_model_pins_revision_and_skips_hub_kernels() -> None:
    _FakeAuto.calls = []
    load_model(_FakeAuto, "org/model", "abc123", num_labels=3)
    call = _FakeAuto.calls[0]
    assert call["checkpoint"] == "org/model"
    assert call["revision"] == "abc123"
    assert call["use_kernels"] is False
    assert call["num_labels"] == 3


def test_load_model_seeds_first() -> None:
    _FakeAuto.calls = []
    torch.manual_seed(SEED + 1)
    load_model(_FakeAuto, "org/model", "abc123")
    assert _FakeAuto.calls[0]["seed"] == SEED
