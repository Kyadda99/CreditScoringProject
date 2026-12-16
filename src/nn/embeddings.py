"""Penultimate-layer embeddings of the document CNN: neighbours and t-SNE.

Every page becomes the 512 values the ResNet's average pool hands to its
classification head. Pages the network finds alike lie close together, which
the nearest neighbours and a two-dimensional t-SNE map make visible.
"""

from __future__ import annotations

import argparse
import copy
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader

from config import (
    DOCUMENT_MODEL_PATH,
    DOCUMENTS_DIR,
    MLFLOW_TRACKING_URI,
    NN_REPORT_DIR,
    RANDOM_STATE,
)
from nn.artifact import load_nn_bundle
from nn.device import select_device
from nn.document_training import (
    BATCH_SIZE,
    DOCUMENT_EXPERIMENT_NAME,
    DocumentImages,
)
from nn.documents_data import DOCUMENT_CLASSES
from nn.image_model import DocumentResNet, eval_transforms, load_document_cnn
from nn.training import mlflow_run
from trainer import threaded

logger = logging.getLogger(__name__)

EMBEDDING_DIR: Path = NN_REPORT_DIR / "embeddings"
# Neighbours shown and scored per page; small enough to read in a gallery.
K_NEIGHBOURS = 5
# The usual t-SNE default; 1,600 pages leave plenty of points per neighbourhood.
TSNE_PERPLEXITY = 30
# Classes in the gallery: the two purest and the two least pure.
GALLERY_CLASSES = 4


def extract_embeddings(
    model: DocumentResNet, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Average-pool features `[N, 512]` and labels `[N]` for every page.

    A copy of `model` with its head replaced by `Identity` is used, so the
    caller's model keeps its classifier.
    """
    body = copy.deepcopy(model)
    body.fc = nn.Identity()
    body.to(device).eval()
    vectors, labels = [], []
    with torch.inference_mode():
        for images, targets in loader:
            vectors.append(body(images.to(device)).cpu().numpy())
            labels.append(targets.numpy())
    return np.concatenate(vectors), np.concatenate(labels)


def nearest_neighbours(vectors: np.ndarray, k: int = K_NEIGHBOURS) -> np.ndarray:
    """The `k` nearest other rows of each row by cosine distance, `[N, k]`.

    Each row's own index is removed wherever it lands, so a duplicate page at
    distance zero cannot displace it and leave the row as its own neighbour.
    """
    index = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(vectors)
    _, found = index.kneighbors(vectors)
    return np.array(
        [[j for j in row if j != i][:k] for i, row in enumerate(found)], dtype=int
    )


def neighbour_purity(
    neighbours: np.ndarray, labels: np.ndarray, classes: Sequence[str]
) -> pd.DataFrame:
    """Per class, the share of its pages' neighbours that share their class.

    Returns:
        Columns `class`, `purity`, `pages`, purest class first.
    """
    same = (labels[neighbours] == labels[:, None]).mean(axis=1)
    rows = [
        {
            "class": name,
            "purity": float(same[labels == index].mean()),
            "pages": int((labels == index).sum()),
        }
        for index, name in enumerate(classes)
        if (labels == index).any()
    ]
    return (
        pd.DataFrame(rows, columns=["class", "purity", "pages"])
        .sort_values("purity", ascending=False, kind="stable")
        .reset_index(drop=True)
    )


def plot_tsne(
    vectors: np.ndarray,
    labels: np.ndarray,
    classes: Sequence[str],
    path: Path,
    perplexity: float = TSNE_PERPLEXITY,
) -> Path:
    """Scatter a t-SNE map of the L2-normalised vectors, one colour per class."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = TSNE(
        perplexity=perplexity, init="pca", random_state=RANDOM_STATE
    ).fit_transform(normalize(vectors))
    colours = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(10, 8))
    for index, name in enumerate(classes):
        mask = labels == index
        if mask.any():
            ax.scatter(*points[mask].T, s=8, color=colours(index), label=name)
    ax.set_title("t-SNE of CNN embeddings, test pages")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8, markerscale=2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_neighbour_gallery(
    dataset: DocumentImages,
    neighbours: np.ndarray,
    labels: np.ndarray,
    classes: Sequence[str],
    query_indices: Sequence[int],
    path: Path,
) -> Path:
    """One row per query page: the page, then its neighbours with their classes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = neighbours.shape[1] + 1
    fig, axes = plt.subplots(
        len(query_indices),
        columns,
        figsize=(2 * columns, 2.6 * len(query_indices)),
        squeeze=False,
    )
    for row, query in enumerate(query_indices):
        for column, page in enumerate([query, *neighbours[query]]):
            ax = axes[row][column]
            with Image.open(dataset.samples[page][0]) as image:
                ax.imshow(image.convert("L"), cmap="gray")
            name = classes[labels[page]]
            ax.set_title(f"query: {name}" if column == 0 else name, fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def _gallery_queries(
    purity: pd.DataFrame, labels: np.ndarray, classes: Sequence[str]
) -> list[int]:
    """The first page of the purest and least pure classes."""
    half = GALLERY_CLASSES // 2
    names = list(purity["class"].head(half)) + list(purity["class"].tail(half))
    picked = list(dict.fromkeys(names))
    return [int(np.flatnonzero(labels == classes.index(name))[0]) for name in picked]


def run_embeddings(
    bundle: Path = DOCUMENT_MODEL_PATH,
    documents: Path = DOCUMENTS_DIR,
    out_dir: Path = EMBEDDING_DIR,
    track: bool = True,
    device: torch.device | None = None,
    *,
    perplexity: float = TSNE_PERPLEXITY,
) -> pd.DataFrame:
    """Embed the test pages, score their neighbours and draw both plots.

    The bundle is only read. Writes `tsne.png`, `neighbours.png` and
    `neighbour_purity.csv` to `out_dir`.

    Returns:
        The neighbour purity table.
    """
    state_dict, metadata = load_nn_bundle(bundle)
    model = load_document_cnn(state_dict, metadata)
    classes = list(DOCUMENT_CLASSES)
    dataset = DocumentImages(
        documents / "test", eval_transforms(int(metadata["image_size"]))
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE)
    vectors, labels = extract_embeddings(model, loader, device or select_device())
    with threaded(), threadpool_limits(limits=1):
        neighbours = nearest_neighbours(vectors)
        purity = neighbour_purity(neighbours, labels, classes)
        tsne_path = plot_tsne(
            vectors, labels, classes, out_dir / "tsne.png", perplexity=perplexity
        )
    gallery_path = plot_neighbour_gallery(
        dataset,
        neighbours,
        labels,
        classes,
        _gallery_queries(purity, labels, classes),
        out_dir / "neighbours.png",
    )
    table_path = out_dir / "neighbour_purity.csv"
    purity.to_csv(table_path, index=False)
    mean_purity = float((labels[neighbours] == labels[:, None]).mean(axis=1).mean())
    logger.info("Mean neighbour purity %.3f\n%s", mean_purity, purity.to_string())
    if track:
        import mlflow

        mlflow.set_experiment(DOCUMENT_EXPERIMENT_NAME)
    with mlflow_run(track, "cnn_embeddings"):
        if track:
            mlflow.log_params(
                {"k": K_NEIGHBOURS, "perplexity": perplexity, "pages": len(labels)}
            )
            mlflow.log_metric("mean_purity", mean_purity)
            for path in (tsne_path, gallery_path, table_path):
                mlflow.log_artifact(str(path))
    return purity


def build_parser() -> argparse.ArgumentParser:
    """CLI for `cs-nn-embed`."""
    parser = argparse.ArgumentParser(
        description="CNN embeddings of the test pages: neighbours and t-SNE."
    )
    parser.add_argument("--bundle", type=Path, default=DOCUMENT_MODEL_PATH)
    parser.add_argument("--documents", type=Path, default=DOCUMENTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=EMBEDDING_DIR)
    parser.add_argument("--device", default=None, help="e.g. cpu or cuda.")
    parser.add_argument(
        "--track",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Record the run in MLflow; --no-track skips it.",
    )
    return parser


def cli() -> None:
    """Entry point for `uv run cs-nn-embed`."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(message)s", force=True
    )
    args = build_parser().parse_args()
    if args.track:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    run_embeddings(
        bundle=args.bundle,
        documents=args.documents,
        out_dir=args.out_dir,
        track=args.track,
        device=torch.device(args.device) if args.device else None,
    )
