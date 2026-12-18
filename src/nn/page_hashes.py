"""Pixel hashes of document pages, for finding duplicates across splits.

Kept apart from the rest of the document code so a worker process that
imports it does not load torch.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

from PIL import Image


def pixel_hash(data: bytes) -> str:
    """Hash the decoded grayscale pixels, so re-encoded copies still match."""
    with Image.open(io.BytesIO(data)) as image:
        gray = image.convert("L")
        return hashlib.sha256(f"{gray.size}".encode() + gray.tobytes()).hexdigest()


def hash_file(path: Path) -> list[tuple[str, int]]:
    """Return `(pixel hash, label)` for every row of one parquet file, in order."""
    import pyarrow.parquet as pq

    rows: list[tuple[str, int]] = []
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=256, columns=["image", "label"]
    ):
        cells = batch.column("image").to_pylist()
        labels = batch.column("label").to_pylist()
        rows += [
            (pixel_hash(cell["bytes"]), label)
            for cell, label in zip(cells, labels, strict=True)
        ]
    return rows
