"""Page-layout detection on RVL-CDIP test pages with a pretrained detector.

A layout detector trained on DocLayNet finds regions such as text blocks,
titles, tables and pictures. It runs on the original-resolution scans of a few
test pages per document class; the boxes are drawn and counted per class.
Offline only: nothing here is served.
"""

from __future__ import annotations

import argparse
import io
import logging
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageDraw
from torch import Tensor

from config import (
    DOCUMENTS_DIR,
    MLFLOW_TRACKING_URI,
    NN_REPORT_DIR,
    RANDOM_STATE,
    RVL_CDIP_DIR,
)
from nn.device import select_device
from nn.document_training import DOCUMENT_EXPERIMENT_NAME
from nn.documents_data import _split_files
from nn.training import mlflow_run

logger = logging.getLogger(__name__)

LAYOUT_CHECKPOINT = "docling-project/docling-layout-heron"
LAYOUT_REVISION = "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8"
# Below 0.5 the detector adds overlapping low-confidence duplicates.
SCORE_THRESHOLD = 0.5
PAGES_PER_CLASS = 2
LAYOUT_DOCUMENT_CLASSES: tuple[str, ...] = (
    "letter",
    "form",
    "invoice",
    "scientific_publication",
    "handwritten",
    "advertisement",
)
LAYOUT_REPORT_DIR = NN_REPORT_DIR / "layout"
LAYOUT_RUN_NAME = "layout_detection"

# One colour per region label of the detector, so overlapping boxes of
# different labels stay distinguishable in the drawings.
LABEL_COLOURS: dict[str, tuple[int, int, int]] = {
    "text": (170, 110, 40),
    "title": (230, 25, 75),
    "section_header": (0, 160, 200),
    "page_header": (60, 180, 75),
    "page_footer": (0, 0, 128),
    "picture": (0, 128, 128),
    "table": (245, 130, 48),
    "form": (145, 30, 180),
    "key_value_region": (240, 50, 230),
    "caption": (128, 128, 0),
    "footnote": (128, 0, 0),
    "list_item": (70, 140, 240),
    "formula": (255, 200, 0),
    "code": (100, 100, 100),
    "document_index": (0, 210, 120),
    "checkbox_selected": (200, 0, 100),
    "checkbox_unselected": (120, 60, 200),
}
_UNKNOWN_COLOUR = (0, 0, 0)


@dataclass(frozen=True)
class Detection:
    """One detected region; `box` is (x0, y0, x1, y1) in page pixels."""

    label: str
    score: float
    box: tuple[float, float, float, float]


Detector = Callable[[Image.Image], list[Detection]]


def select_pages(
    documents: Path,
    classes: Sequence[str],
    per_class: int,
    seed: int = RANDOM_STATE,
) -> list[tuple[str, int]]:
    """Pick `per_class` test pages per class as `(class, parquet row)`.

    Rows come from the file names `test_{row:06d}.png` that the document
    preparation writes, so they index the source test parquet.

    Raises:
        ValueError: A class has fewer than `per_class` pages.
    """
    rng = random.Random(seed)
    chosen = []
    for name in classes:
        files = sorted((documents / "test" / name).glob("test_*.png"))
        if len(files) < per_class:
            raise ValueError(
                f"{name} has {len(files)} test pages, fewer than {per_class}"
            )
        picked = sorted(rng.sample(files, per_class))
        chosen.extend((name, int(path.stem.split("_")[1])) for path in picked)
    return chosen


def load_original_pages(source: Path, rows: Sequence[int]) -> dict[int, Image.Image]:
    """Read the original page images of `rows` from one parquet file."""
    import pyarrow.parquet as pq

    cells = pq.read_table(source, columns=["image"]).column("image").take(list(rows))
    pages = {}
    for row, cell in zip(rows, cells.to_pylist(), strict=True):
        with Image.open(io.BytesIO(cell["bytes"])) as image:
            image.load()
            pages[row] = image.copy()
    return pages


def to_detections(
    result: Mapping[str, Tensor], id2label: Mapping[int, str]
) -> list[Detection]:
    """Turn one `post_process_object_detection` result into detections.

    The detector scores every box against every label, so one box can come
    back under several labels; only its best-scoring label is kept.

    Returns:
        Detections sorted by score, highest first.
    """
    best: dict[tuple[float, ...], Detection] = {}
    for score, label, box in zip(
        result["scores"].tolist(),
        result["labels"].tolist(),
        result["boxes"].tolist(),
        strict=True,
    ):
        key = tuple(box)
        if key not in best or score > best[key].score:
            best[key] = Detection(id2label[label], score, key)
    detections = list(best.values())
    return sorted(detections, key=lambda d: d.score, reverse=True)


def draw_detections(
    image: Image.Image, detections: Sequence[Detection], path: Path
) -> Path:
    """Save an RGB copy of `image` with each box and its `label score`."""
    canvas = image.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    width = max(1, round(min(canvas.size) / 300))
    for detection in detections:
        colour = LABEL_COLOURS.get(detection.label, _UNKNOWN_COLOUR)
        draw.rectangle(detection.box, outline=colour, width=width)
        x0, y0 = detection.box[0], detection.box[1]
        draw.text(
            (x0 + 2, max(0.0, y0 - 11)),
            f"{detection.label} {detection.score:.2f}",
            fill=colour,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return path


def count_regions(pages: Sequence[tuple[str, list[Detection]]]) -> pd.DataFrame:
    """Mean number of boxes per page, by document class and region label."""
    rows = [
        {"document_class": name, "page": i, "label": d.label}
        for i, (name, detections) in enumerate(pages)
        for d in detections
    ]
    pages_per_class = pd.Series([name for name, _ in pages]).value_counts()
    if rows:
        counts = (
            pd.DataFrame(rows)
            .groupby(["document_class", "label"])
            .size()
            .unstack(fill_value=0)
        )
    else:
        counts = pd.DataFrame()
    counts = counts.reindex(sorted(pages_per_class.index), fill_value=0)
    counts = counts.reindex(columns=sorted(counts.columns))
    means = counts.div(pages_per_class.reindex(counts.index), axis=0).astype(float)
    means.index.name = "document_class"
    means.columns.name = None
    return means


def load_detector(
    checkpoint: str = LAYOUT_CHECKPOINT,
    revision: str = LAYOUT_REVISION,
    device: torch.device | None = None,
    threshold: float = SCORE_THRESHOLD,
) -> Detector:
    """Load the pretrained detector and return a page -> detections function.

    Pages are converted to RGB first: the scans are grayscale and the
    detector expects three channels.
    """
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    device = device if device is not None else select_device()
    processor = AutoImageProcessor.from_pretrained(checkpoint, revision=revision)
    # use_kernels=False: the default fetches unpinned kernel code from the Hub.
    model = AutoModelForObjectDetection.from_pretrained(
        checkpoint, revision=revision, use_kernels=False
    )
    model = model.to(device).eval()

    def detect(image: Image.Image) -> list[Detection]:
        rgb = image.convert("RGB")
        with torch.no_grad():
            inputs = processor(images=rgb, return_tensors="pt").to(device)
            outputs = model(**inputs)
        result = processor.post_process_object_detection(
            outputs, threshold=threshold, target_sizes=[rgb.size[::-1]]
        )[0]
        return to_detections(result, model.config.id2label)

    return detect


def run_layout_detection(
    detector: Detector,
    documents: Path = DOCUMENTS_DIR,
    source: Path = RVL_CDIP_DIR,
    out_dir: Path = LAYOUT_REPORT_DIR,
    track: bool = True,
    *,
    classes: Sequence[str] = LAYOUT_DOCUMENT_CLASSES,
    per_class: int = PAGES_PER_CLASS,
    params: Mapping[str, object] | None = None,
) -> pd.DataFrame:
    """Detect regions on the chosen test pages and write drawings and tables.

    Writes `<class>_<row>.png` per page, `detections.csv` and
    `region_counts.csv` to `out_dir`, and with `track` logs them to the
    documents experiment together with `params`.

    Returns:
        Mean boxes per page by document class and region label.
    """
    pages = select_pages(documents, classes, per_class)
    images = load_original_pages(
        _split_files(source, "test")[0], [row for _, row in pages]
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    found, records, drawings = [], [], []
    for name, row in pages:
        detections = detector(images[row])
        found.append((name, detections))
        drawings.append(
            draw_detections(images[row], detections, out_dir / f"{name}_{row:06d}.png")
        )
        records.extend(
            {
                "document_class": name,
                "row": row,
                "label": d.label,
                "score": d.score,
                "x0": d.box[0],
                "y0": d.box[1],
                "x1": d.box[2],
                "y1": d.box[3],
            }
            for d in detections
        )
    detections_path = out_dir / "detections.csv"
    pd.DataFrame(
        records,
        columns=["document_class", "row", "label", "score", "x0", "y0", "x1", "y1"],
    ).to_csv(detections_path, index=False)
    counts = count_regions(found)
    counts_path = out_dir / "region_counts.csv"
    counts.to_csv(counts_path)
    mean_boxes = len(records) / len(pages)
    logger.info("Mean boxes per page %.1f\n%s", mean_boxes, counts.to_string())

    if track:
        import mlflow

        mlflow.set_experiment(DOCUMENT_EXPERIMENT_NAME)
    with mlflow_run(track, LAYOUT_RUN_NAME):
        if track:
            mlflow.log_params({**(params or {}), "pages": len(pages)})
            mlflow.log_metric("mean_boxes_per_page", mean_boxes)
            for path in (*drawings, detections_path, counts_path):
                mlflow.log_artifact(str(path))
    return counts


def build_parser() -> argparse.ArgumentParser:
    """CLI for `cs-detect-layout`."""
    parser = argparse.ArgumentParser(
        description="Detect page-layout regions on a few RVL-CDIP test pages."
    )
    parser.add_argument("--documents", type=Path, default=DOCUMENTS_DIR)
    parser.add_argument("--source", type=Path, default=RVL_CDIP_DIR)
    parser.add_argument("--out-dir", type=Path, default=LAYOUT_REPORT_DIR)
    parser.add_argument("--threshold", type=float, default=SCORE_THRESHOLD)
    parser.add_argument("--device", default=None, help="e.g. cpu or cuda.")
    parser.add_argument(
        "--track",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Record the run in MLflow; --no-track skips it.",
    )
    return parser


def cli() -> None:
    """Entry point for `uv run cs-detect-layout`."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(message)s", force=True
    )
    args = build_parser().parse_args()
    if args.track:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    detector = load_detector(
        device=torch.device(args.device) if args.device else None,
        threshold=args.threshold,
    )
    run_layout_detection(
        detector,
        documents=args.documents,
        source=args.source,
        out_dir=args.out_dir,
        track=args.track,
        params={
            "checkpoint": LAYOUT_CHECKPOINT,
            "revision": LAYOUT_REVISION,
            "threshold": args.threshold,
        },
    )
