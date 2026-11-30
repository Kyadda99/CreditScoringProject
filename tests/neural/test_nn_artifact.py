"""Saving and loading neural-network bundles."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from nn import artifact as artifact_module
from nn.artifact import load_nn_bundle, save_nn_bundle
from nn.text_model import TextLSTMClassifier
from nn.tokenizer import Vocabulary, pad_batch

HYPERPARAMETERS = {
    "vocab_size": 12,
    "embed_dim": 4,
    "hidden_dim": 3,
    "num_classes": 2,
    "dropout": 0.1,
    "bidirectional": True,
}


def _text_metadata(vocab: Vocabulary) -> dict:
    return {
        "kind": "text",
        "classes": ["car", "credit_card"],
        "vocab": vocab.to_dict(),
        "max_len": 16,
        "hyperparameters": HYPERPARAMETERS,
        "metrics": {"test_macro_f1": 0.5},
    }


def test_round_trip_restores_weights_and_metadata(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = TextLSTMClassifier(**HYPERPARAMETERS).eval()
    vocab = Vocabulary(["credit", "card", "car"])
    path = tmp_path / "nn" / "text_lstm.pt"
    save_nn_bundle(path, model, _text_metadata(vocab))

    state_dict, metadata = load_nn_bundle(path)
    assert _text_metadata(vocab).items() <= metadata.items()

    rebuilt = TextLSTMClassifier(**metadata["hyperparameters"]).eval()
    rebuilt.load_state_dict(state_dict)
    restored = Vocabulary.from_dict(metadata["vocab"])
    ids, lengths = pad_batch([restored.encode("credit card", metadata["max_len"])])
    with torch.no_grad():
        torch.testing.assert_close(rebuilt(ids, lengths), model(ids, lengths))


def test_file_loads_with_weights_only(tmp_path: Path) -> None:
    path = tmp_path / "bundle.pt"
    save_nn_bundle(path, torch.nn.Linear(2, 2), {"kind": "text", "classes": ["a"]})
    raw = torch.load(path, weights_only=True)
    assert set(raw) == {"state_dict", "metadata"}


def test_saved_tensors_are_on_the_cpu(tmp_path: Path) -> None:
    path = tmp_path / "bundle.pt"
    save_nn_bundle(path, torch.nn.Linear(2, 2), {"kind": "text", "classes": ["a"]})
    state_dict, _ = load_nn_bundle(path)
    assert all(tensor.device.type == "cpu" for tensor in state_dict.values())


def test_metadata_that_json_cannot_hold_is_rejected_before_writing(
    tmp_path: Path,
) -> None:
    path = tmp_path / "bundle.pt"
    with pytest.raises(TypeError):
        save_nn_bundle(path, torch.nn.Linear(2, 2), {"kind": "text", "path": Path("x")})
    assert not path.exists()


def test_str_subclasses_and_tuples_are_stored_as_plain_json_types(
    tmp_path: Path,
) -> None:
    path = tmp_path / "bundle.pt"
    metadata = {
        "kind": "text",
        "torch_version": torch.__version__,
        "shape": (1, 2),
    }
    save_nn_bundle(path, torch.nn.Linear(2, 2), metadata)
    _, loaded = load_nn_bundle(path)
    assert type(loaded["torch_version"]) is str
    assert loaded["shape"] == [1, 2]


def test_save_stamps_torch_version_and_time(tmp_path: Path) -> None:
    path = tmp_path / "bundle.pt"
    save_nn_bundle(path, torch.nn.Linear(2, 2), {"kind": "text"})
    _, metadata = load_nn_bundle(path)
    assert metadata["torch_version"] == str(torch.__version__)
    assert "T" in metadata["trained_at"]


def test_save_keeps_stamps_the_caller_set(tmp_path: Path) -> None:
    path = tmp_path / "bundle.pt"
    stamps = {"kind": "text", "torch_version": "2.0", "trained_at": "then"}
    save_nn_bundle(path, torch.nn.Linear(2, 2), stamps)
    assert stamps.items() <= load_nn_bundle(path)[1].items()


def test_save_does_not_modify_the_callers_metadata(tmp_path: Path) -> None:
    metadata = {"kind": "text"}
    save_nn_bundle(tmp_path / "bundle.pt", torch.nn.Linear(2, 2), metadata)
    assert metadata == {"kind": "text"}


def test_failed_save_leaves_the_previous_bundle_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "bundle.pt"
    save_nn_bundle(path, torch.nn.Linear(2, 2), {"kind": "text", "run": 1})

    def broken_save(value: object, target: Path) -> None:
        Path(target).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(artifact_module.torch, "save", broken_save)
    with pytest.raises(OSError, match="disk full"):
        save_nn_bundle(path, torch.nn.Linear(2, 2), {"kind": "text", "run": 2})
    assert load_nn_bundle(path)[1]["run"] == 1
    assert list(tmp_path.iterdir()) == [path]


def test_loading_a_bundle_from_another_torch_release_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "bundle.pt"
    save_nn_bundle(
        path, torch.nn.Linear(2, 2), {"kind": "text", "torch_version": "1.0.0"}
    )
    with caplog.at_level("WARNING", logger="nn.artifact"):
        load_nn_bundle(path)
    assert "1.0.0" in caplog.text


def test_metadata_needs_a_kind(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="kind"):
        save_nn_bundle(tmp_path / "bundle.pt", torch.nn.Linear(2, 2), {})


def test_loading_a_file_that_is_not_a_bundle_fails(tmp_path: Path) -> None:
    path = tmp_path / "state.pt"
    torch.save(torch.nn.Linear(2, 2).state_dict(), path)
    with pytest.raises(ValueError, match="not a model bundle"):
        load_nn_bundle(path)


@pytest.mark.parametrize(
    ("name", "command"),
    [
        ("text_lstm.pt", "uv run cs-train-text$"),
        ("document_cnn.pt", "uv run cs-train-documents$"),
        ("missing.pt", "cs-train-text or .*cs-train-documents"),
    ],
)
def test_loading_a_missing_file_names_the_training_command(
    tmp_path: Path, name: str, command: str
) -> None:
    with pytest.raises(FileNotFoundError, match=command):
        load_nn_bundle(tmp_path / name)
