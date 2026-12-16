"""ONNX export of the networks: parity with PyTorch and input shapes."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from config import DOCUMENT_MODEL_FILENAME, TEXT_MODEL_FILENAME
from conftest import mlflow_experiment
from neural.conftest import TEXT_CLASSES, TEXT_MAX_LEN, TEXT_TOKENS
from neural.test_document_training import write_tiny_documents
from nn import export
from nn.artifact import load_nn_bundle, save_nn_bundle
from nn.document_training import DOCUMENT_EXPERIMENT_NAME
from nn.export import (
    BENCHMARK_COLUMNS,
    CNN_ONNX_FILENAME,
    LSTM_ONNX_FILENAME,
    export_document_cnn,
    export_text_lstm,
    lstm_onnx_inputs,
    measure_latency,
    measure_throughput,
    onnx_session,
    run_export,
    run_onnx,
)
from nn.image_model import load_document_cnn
from nn.inference import TextClassifier
from nn.text_model import TextLSTMClassifier
from nn.text_training import TEXT_EXPERIMENT_NAME
from nn.tokenizer import Vocabulary, pad_batch


@pytest.fixture(scope="module")
def document_cnn(model_dir: Path) -> tuple[torch.nn.Module, int]:
    state_dict, metadata = load_nn_bundle(model_dir / DOCUMENT_MODEL_FILENAME)
    return load_document_cnn(state_dict, metadata), int(metadata["image_size"])


@pytest.fixture(scope="module")
def cnn_onnx(
    document_cnn: tuple[torch.nn.Module, int], tmp_path_factory: pytest.TempPathFactory
) -> Path:
    model, image_size = document_cnn
    path = tmp_path_factory.mktemp("onnx") / "document_cnn.onnx"
    return export_document_cnn(model, image_size, path)


def _torch_logits(model: torch.nn.Module, images: torch.Tensor) -> np.ndarray:
    with torch.inference_mode():
        return model(images).numpy()


def test_cnn_onnx_matches_pytorch(
    document_cnn: tuple[torch.nn.Module, int], cnn_onnx: Path
) -> None:
    model, image_size = document_cnn
    images = torch.rand(2, 3, image_size, image_size, generator=torch.manual_seed(1))
    logits = run_onnx(onnx_session(cnn_onnx, threads=1), {"images": images.numpy()})
    np.testing.assert_allclose(logits, _torch_logits(model, images), atol=1e-4)


def test_cnn_onnx_accepts_other_batch_sizes(
    document_cnn: tuple[torch.nn.Module, int], cnn_onnx: Path
) -> None:
    model, image_size = document_cnn
    session = onnx_session(cnn_onnx, threads=1)
    single = torch.rand(1, 3, image_size, image_size, generator=torch.manual_seed(2))
    one = run_onnx(session, {"images": single.numpy()})
    many = run_onnx(
        session, {"images": np.zeros((32, 3, image_size, image_size), np.float32)}
    )
    assert one.shape == (1, 3)
    assert many.shape == (32, 3)
    np.testing.assert_allclose(one, _torch_logits(model, single), atol=1e-4)


def test_export_creates_parent_directory(
    document_cnn: tuple[torch.nn.Module, int], tmp_path: Path
) -> None:
    model, image_size = document_cnn
    path = export_document_cnn(model, image_size, tmp_path / "a" / "b" / "cnn.onnx")
    assert path.is_file()


TEXTS = {
    1: "loan",
    3: "loan card credit",
    TEXT_MAX_LEN: " ".join(["pay", "car"] * TEXT_MAX_LEN),
}


def _assert_text_parity(classifier: TextClassifier, path: Path) -> None:
    session = onnx_session(path, threads=1)
    for length, text in TEXTS.items():
        token_ids, lengths = pad_batch([classifier.vocab.encode(text, TEXT_MAX_LEN)])
        assert int(lengths[0]) == length
        with torch.inference_mode():
            expected = classifier.model(token_ids, lengths).numpy()
        actual = run_onnx(session, lstm_onnx_inputs(token_ids, lengths))
        np.testing.assert_allclose(actual, expected, atol=1e-4)


def test_lstm_onnx_matches_pytorch_per_text(model_dir: Path, tmp_path: Path) -> None:
    classifier = TextClassifier.from_artifact(model_dir / TEXT_MODEL_FILENAME)
    _assert_text_parity(
        classifier, export_text_lstm(classifier.model, tmp_path / "lstm.onnx")
    )


def test_lstm_onnx_takes_one_unpadded_text(model_dir: Path, tmp_path: Path) -> None:
    classifier = TextClassifier.from_artifact(model_dir / TEXT_MODEL_FILENAME)
    path = export_text_lstm(classifier.model, tmp_path / "lstm.onnx")
    (token_input,) = onnx_session(path, threads=1).get_inputs()
    assert token_input.name == "token_ids"
    assert token_input.shape[0] == 1
    assert isinstance(token_input.shape[1], str)
    token_ids, lengths = pad_batch([[2, 3, 4], [5]])
    with pytest.raises(ValueError, match="one text"):
        lstm_onnx_inputs(token_ids, lengths)


def test_lstm_onnx_inputs_drop_padding() -> None:
    token_ids = torch.tensor([[2, 3, Vocabulary.PAD, Vocabulary.PAD]])
    inputs = lstm_onnx_inputs(token_ids, torch.tensor([2]))
    np.testing.assert_array_equal(inputs["token_ids"], [[2, 3]])
    assert inputs["token_ids"].dtype == np.int64


def test_legacy_bundle_without_num_layers_exports(
    model_dir: Path, tmp_path: Path
) -> None:
    _, metadata = load_nn_bundle(model_dir / TEXT_MODEL_FILENAME)
    assert "num_layers" not in metadata["hyperparameters"]
    classifier = TextClassifier.from_artifact(model_dir / TEXT_MODEL_FILENAME)
    _assert_text_parity(
        classifier, export_text_lstm(classifier.model, tmp_path / "lstm.onnx")
    )


def test_two_layer_bundle_exports_on_cpu(tmp_path: Path) -> None:
    torch.manual_seed(3)
    vocab = Vocabulary(TEXT_TOKENS)
    hyperparameters = {
        "vocab_size": len(vocab),
        "embed_dim": 8,
        "hidden_dim": 8,
        "num_classes": len(TEXT_CLASSES),
        "dropout": 0.2,
        "bidirectional": True,
        "num_layers": 2,
    }
    bundle = tmp_path / TEXT_MODEL_FILENAME
    save_nn_bundle(
        bundle,
        TextLSTMClassifier(**hyperparameters),
        {
            "kind": "text",
            "classes": TEXT_CLASSES,
            "vocab": vocab.to_dict(),
            "max_len": TEXT_MAX_LEN,
            "hyperparameters": hyperparameters,
        },
    )
    classifier = TextClassifier.from_artifact(bundle)
    _assert_text_parity(
        classifier, export_text_lstm(classifier.model, tmp_path / "lstm.onnx")
    )


def test_measure_latency_reports_median_and_p95() -> None:
    calls: list[int] = []
    stats = measure_latency(lambda: calls.append(1), repeats=10, warmup=2)
    assert len(calls) == 12
    assert 0 <= stats.median_ms <= stats.p95_ms


def test_measure_throughput_counts_items_per_second() -> None:
    assert measure_throughput(lambda: None, items_per_call=4, calls=3) > 0


def _descriptions(path: Path) -> Path:
    rows = [
        (f"{label} loan number {i} for my {label}", label)
        for label in TEXT_CLASSES
        for i in range(20)
    ]
    pd.DataFrame(rows, columns=["desc", "purpose"]).to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def export_run(
    model_dir: Path, tmp_path_factory: pytest.TempPathFactory
) -> tuple[pd.DataFrame, Path, dict[str, str]]:
    root = tmp_path_factory.mktemp("export_run")
    bundles = [model_dir / TEXT_MODEL_FILENAME, model_dir / DOCUMENT_MODEL_FILENAME]
    before = {path.name: _md5(path) for path in bundles}
    threads = torch.get_num_threads()
    table = run_export(
        text_bundle=bundles[0],
        document_bundle=bundles[1],
        data=_descriptions(root / "descriptions.csv"),
        documents=write_tiny_documents(root / "documents"),
        out_dir=root / "onnx",
        report_path=root / "reports" / "onnx_benchmark.csv",
        threads=1,
        track=False,
        min_class_count=5,
        repeats=3,
        warmup=1,
    )
    assert torch.get_num_threads() == threads
    return table, root, before


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def test_run_export_writes_files_and_four_rows(
    export_run: tuple[pd.DataFrame, Path, dict[str, str]],
) -> None:
    table, root, _ = export_run
    assert (root / "onnx" / CNN_ONNX_FILENAME).is_file()
    assert (root / "onnx" / LSTM_ONNX_FILENAME).is_file()
    written = pd.read_csv(root / "reports" / "onnx_benchmark.csv")
    assert list(written.columns) == BENCHMARK_COLUMNS
    assert sorted(zip(written["model"], written["runtime"], strict=True)) == [
        ("document_cnn", "onnx"),
        ("document_cnn", "pytorch"),
        ("text_lstm", "onnx"),
        ("text_lstm", "pytorch"),
    ]
    assert (written["max_abs_diff"] < 1e-4).all()
    assert (written["argmax_agreement"] == 1.0).all()
    assert (written["file_mb"] > 0).all()
    assert (written["threads"] == 1).all()
    assert len(table) == 4


def test_run_export_never_writes_bundles(
    export_run: tuple[pd.DataFrame, Path, dict[str, str]], model_dir: Path
) -> None:
    _, _, before = export_run
    assert {name: _md5(model_dir / name) for name in before} == before


def test_cli_passes_its_arguments_to_run_export(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(export, "run_export", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cs-nn-export",
            "--text-bundle", str(tmp_path / "t.pt"),
            "--document-bundle", str(tmp_path / "d.pt"),
            "--data", str(tmp_path / "data.csv"),
            "--min-class-count", "7",
            "--documents", str(tmp_path / "docs"),
            "--out-dir", str(tmp_path / "onnx"),
            "--report", str(tmp_path / "r.csv"),
            "--threads", "2",
            "--no-track",
        ],
    )  # fmt: skip
    export.cli()
    assert calls == [
        {
            "text_bundle": tmp_path / "t.pt",
            "document_bundle": tmp_path / "d.pt",
            "data": tmp_path / "data.csv",
            "documents": tmp_path / "docs",
            "out_dir": tmp_path / "onnx",
            "report_path": tmp_path / "r.csv",
            "threads": 2,
            "track": False,
            "min_class_count": 7,
        }
    ]


def test_tracked_export_logs_one_run_per_model(
    model_dir: Path, mlflow_backend: str, tmp_path: Path
) -> None:
    import mlflow

    for name in (TEXT_EXPERIMENT_NAME, DOCUMENT_EXPERIMENT_NAME):
        mlflow_experiment(name, tmp_path / "artifacts" / name)
    run_export(
        text_bundle=model_dir / TEXT_MODEL_FILENAME,
        document_bundle=model_dir / DOCUMENT_MODEL_FILENAME,
        data=_descriptions(tmp_path / "descriptions.csv"),
        documents=write_tiny_documents(tmp_path / "documents"),
        out_dir=tmp_path / "onnx",
        report_path=tmp_path / "onnx_benchmark.csv",
        threads=1,
        track=True,
        min_class_count=5,
        repeats=2,
        warmup=1,
    )
    for experiment, run_name in (
        (TEXT_EXPERIMENT_NAME, "lstm_onnx"),
        (DOCUMENT_EXPERIMENT_NAME, "cnn_onnx"),
    ):
        runs = mlflow.search_runs(experiment_names=[experiment])
        assert runs["tags.mlflow.runName"].tolist() == [run_name]
        run = runs.iloc[0]
        assert run["params.threads"] == "1"
        assert int(run["params.opset"]) > 0
        assert run["metrics.onnx_argmax_agreement"] == 1.0
        assert run["metrics.pytorch_max_abs_diff"] == 0.0
