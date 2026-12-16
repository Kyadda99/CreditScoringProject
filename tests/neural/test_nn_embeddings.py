"""Penultimate-layer CNN embeddings, neighbours and their plots."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from config import DOCUMENT_MODEL_FILENAME
from conftest import mlflow_experiment
from neural.test_document_training import write_tiny_documents
from nn import embeddings
from nn.artifact import load_nn_bundle
from nn.document_training import DOCUMENT_EXPERIMENT_NAME, DocumentImages
from nn.embeddings import (
    extract_embeddings,
    nearest_neighbours,
    neighbour_purity,
    run_embeddings,
)
from nn.image_model import eval_transforms, load_document_cnn


@pytest.fixture(scope="module")
def documents(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_tiny_documents(tmp_path_factory.mktemp("documents"))


def test_extract_embeddings_is_512_wide_and_keeps_the_head(
    model_dir: Path, documents: Path
) -> None:
    state_dict, metadata = load_nn_bundle(model_dir / DOCUMENT_MODEL_FILENAME)
    model = load_document_cnn(state_dict, metadata)
    loader = DataLoader(
        DocumentImages(documents / "test", eval_transforms(64)), batch_size=8
    )
    vectors, labels = extract_embeddings(model, loader, torch.device("cpu"))
    assert vectors.shape == (32, 512)
    assert labels.shape == (32,)
    assert isinstance(model.fc, nn.Linear)


def test_neighbours_exclude_self_even_with_duplicates() -> None:
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(6, 4))
    vectors[1] = vectors[0]
    neighbours = nearest_neighbours(vectors, k=2)
    assert neighbours.shape == (6, 2)
    for row, found in enumerate(neighbours):
        assert row not in found
    assert 1 in neighbours[0]
    assert 0 in neighbours[1]


def _two_clusters() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    a = np.array([1.0, 0.0]) + rng.normal(scale=0.01, size=(4, 2))
    b = np.array([0.0, 1.0]) + rng.normal(scale=0.01, size=(4, 2))
    return np.vstack([a, b]), np.array([0] * 4 + [1] * 4)


def test_purity_is_one_for_separated_classes() -> None:
    vectors, labels = _two_clusters()
    table = neighbour_purity(nearest_neighbours(vectors, k=3), labels, ["a", "b"])
    assert table["purity"].tolist() == [1.0, 1.0]
    assert table["pages"].tolist() == [4, 4]
    assert set(table["class"]) == {"a", "b"}


def test_purity_is_sorted_descending() -> None:
    labels = np.array([0, 0, 1, 1])
    neighbours = np.array([[1], [2], [3], [0]])
    table = neighbour_purity(neighbours, labels, ["a", "b"])
    assert table["purity"].tolist() == [0.5, 0.5]
    labels = np.array([0, 0, 1, 1])
    neighbours = np.array([[1], [0], [0], [1]])
    table = neighbour_purity(neighbours, labels, ["a", "b"])
    assert table["class"].tolist() == ["a", "b"]
    assert table["purity"].tolist() == [1.0, 0.0]


def test_run_embeddings_writes_plots_and_table(
    model_dir: Path, documents: Path, tmp_path: Path
) -> None:
    bundle = model_dir / DOCUMENT_MODEL_FILENAME
    before = hashlib.md5(bundle.read_bytes()).hexdigest()
    table = run_embeddings(
        bundle=bundle,
        documents=documents,
        out_dir=tmp_path,
        track=False,
        device=torch.device("cpu"),
        perplexity=5,
    )
    for name in ("tsne.png", "neighbours.png", "neighbour_purity.csv"):
        assert (tmp_path / name).is_file()
    assert len(table) == 16
    assert hashlib.md5(bundle.read_bytes()).hexdigest() == before


def test_cli_passes_its_arguments_to_run_embeddings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        embeddings, "run_embeddings", lambda **kwargs: calls.append(kwargs)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cs-nn-embed",
            "--bundle", str(tmp_path / "d.pt"),
            "--documents", str(tmp_path / "docs"),
            "--out-dir", str(tmp_path / "out"),
            "--device", "cpu",
            "--no-track",
        ],
    )  # fmt: skip
    embeddings.cli()
    assert calls == [
        {
            "bundle": tmp_path / "d.pt",
            "documents": tmp_path / "docs",
            "out_dir": tmp_path / "out",
            "track": False,
            "device": torch.device("cpu"),
        }
    ]


def test_tracked_run_lands_in_the_documents_experiment(
    model_dir: Path,
    documents: Path,
    mlflow_backend: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mlflow

    monkeypatch.chdir(tmp_path)
    mlflow_experiment(DOCUMENT_EXPERIMENT_NAME, tmp_path / "artifacts")
    run_embeddings(
        bundle=model_dir / DOCUMENT_MODEL_FILENAME,
        documents=documents,
        out_dir=tmp_path / "out",
        track=True,
        device=torch.device("cpu"),
        perplexity=5,
    )
    runs = mlflow.search_runs(experiment_names=[DOCUMENT_EXPERIMENT_NAME])
    assert runs["tags.mlflow.runName"].tolist() == ["cnn_embeddings"]
    assert runs.iloc[0]["params.k"] == "5"
    assert 0.0 <= runs.iloc[0]["metrics.mean_purity"] <= 1.0
