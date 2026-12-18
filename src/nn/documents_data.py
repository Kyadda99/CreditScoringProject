"""RVL-CDIP document images: download, subsample and preprocess to PNG.

The source is a parquet mirror on the Hugging Face Hub that keeps the original
grayscale TIFFs and the 16 official labels, 400 train / 100 validation /
100 test images per class.

Usage:
    uv run cs-nn-download-documents
"""

from __future__ import annotations

import io
import logging
import os
import shutil
import sys
import urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from config import DOCUMENTS_DIR, RANDOM_STATE, RVL_CDIP_DIR
from download_data import sha256_file
from nn.page_hashes import hash_file

logger = logging.getLogger(__name__)

HF_REPOSITORY = "jinhybr/rvl_cdip_400_train_val_test"
# Pinned so a later push to the mirror cannot change the data silently.
HF_REVISION = "13462a42e3375e80a9bd46a64c58e1bcaba77874"
PARQUET_FILES: dict[str, str] = {
    "train-00000-of-00002-fdc52038be08b4c4.parquet": (
        "52453ebda303d1e7ab7bf92b4738a148e495f0396e3bc5d98f42ada6123f5dab"
    ),
    "train-00001-of-00002-f58eaf6bb83fd3ad.parquet": (
        "fe62779a9e231ccdf03f5eee3d02e9b64d604deca209aa77a7b7afc6bb652c69"
    ),
    "validation-00000-of-00001-9d1404b06c7fb129.parquet": (
        "24c23524d92976ad12b61b7a8d675faace3d323e99bc584a76f5f98c93233907"
    ),
    "test-00000-of-00001-f6660aa778291464.parquet": (
        "b43ef910e979827b0ac28d75734ebf3e86b83d83f8ec6fa2aec5047d87f3c066"
    ),
}


# Label ids 0-15 of RVL-CDIP in order; this order is also the model output order.
DOCUMENT_CLASSES: tuple[str, ...] = (
    "letter",
    "form",
    "email",
    "handwritten",
    "advertisement",
    "scientific_report",
    "scientific_publication",
    "specification",
    "file_folder",
    "news_article",
    "budget",
    "invoice",
    "presentation",
    "questionnaire",
    "resume",
    "memo",
)

# Class name -> output index. torchvision's ImageFolder numbers the class
# folders alphabetically instead, which disagrees for 14 of the 16 classes, so
# training and serving must both take indices from here.
CLASS_TO_INDEX: dict[str, int] = {name: i for i, name in enumerate(DOCUMENT_CLASSES)}

# Output split name -> split name in the source files.
SOURCE_SPLITS: dict[str, str] = {"train": "train", "val": "validation", "test": "test"}

# The largest balanced counts left after duplicate removal: advertisement
# loses 15 train pages and form loses one validation page.
PER_CLASS: dict[str, int] = {"train": 385, "val": 99, "test": 100}

# Seconds without data before a download gives up instead of hanging.
DOWNLOAD_TIMEOUT = 60


def _split_files(source: Path, source_split: str) -> list[Path]:
    """Return the parquet files of one source split in a stable order."""
    files = sorted(source.glob(f"{source_split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No {source_split}-*.parquet in {source}")
    return files


def _excluded_rows(source: Path, workers: int | None = None) -> dict[str, set[int]]:
    """Find duplicate images across and within the source splits.

    The mirror holds a few pages many times over, sometimes in two splits and
    sometimes under two labels. The first copy in priority order test,
    validation, train is kept, so the evaluation splits stay intact and train
    never holds a test image. Every copy of a page seen with two labels is
    excluded.

    Decoding is CPU-bound and every file is independent, so files are hashed
    in a process pool; the results are merged in the sequential order.

    Args:
        source: Folder with the parquet files.
        workers: Processes; `1` hashes inline. Defaults to one per file, up
            to the CPU count.

    Returns:
        Row ids to skip, keyed by source split name.
    """
    order = ("test", "validation", "train")
    files = [(split, path) for split in order for path in _split_files(source, split)]
    paths = [path for _, path in files]
    if workers is None:
        workers = min(len(paths), os.cpu_count() or 1)
    if workers == 1:
        hashed = [hash_file(path) for path in paths]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            hashed = list(pool.map(hash_file, paths))

    first: dict[str, tuple[str, int]] = {}
    labels: dict[str, set[int]] = defaultdict(set)
    rows_by_hash: dict[str, list[tuple[str, int]]] = defaultdict(list)
    row_in_split: dict[str, int] = defaultdict(int)
    for (source_split, _), rows in zip(files, hashed, strict=True):
        for digest, label in rows:
            row = row_in_split[source_split]
            first.setdefault(digest, (source_split, row))
            labels[digest].add(label)
            rows_by_hash[digest].append((source_split, row))
            row_in_split[source_split] += 1

    excluded: dict[str, set[int]] = defaultdict(set)
    for digest, rows in rows_by_hash.items():
        for source_split, row in rows:
            if len(labels[digest]) > 1 or first[digest] != (source_split, row):
                excluded[source_split].add(row)
    return dict(excluded)


def _select_rows(
    labels: np.ndarray, count: int, seed: int, split: str
) -> dict[int, list[int]]:
    """Pick `count` row ids per class, reproducibly for a given seed.

    Rows labelled -1 are excluded duplicates and never chosen.
    """
    rng = np.random.default_rng(seed)
    chosen: dict[int, list[int]] = {}
    for label_id, name in enumerate(DOCUMENT_CLASSES):
        rows = np.flatnonzero(labels == label_id)
        if len(rows) < count:
            raise ValueError(
                f"{split}: class {name} has {len(rows)} images, {count} requested"
            )
        chosen[label_id] = sorted(rng.choice(rows, size=count, replace=False))
    return chosen


@dataclass(frozen=True)
class _SplitPlan:
    """The rows chosen for one split, ready to be written."""

    files: list[Path]
    file_sizes: list[int]
    wanted: dict[int, int]


def _plan_split(
    source: Path,
    source_split: str,
    count: int,
    seed: int,
    excluded: set[int],
    split: str,
) -> _SplitPlan:
    """Choose one split's rows without writing anything."""
    import pyarrow.parquet as pq

    files = _split_files(source, source_split)
    per_file_labels = [
        pq.read_table(path, columns=["label"]).column("label").to_numpy()
        for path in files
    ]
    labels = np.concatenate(per_file_labels)
    labels[list(excluded)] = -1
    chosen = _select_rows(labels, count, seed, split)
    return _SplitPlan(
        files=files,
        file_sizes=[len(file_labels) for file_labels in per_file_labels],
        wanted={row: label for label, rows in chosen.items() for row in rows},
    )


def _write_split(plan: _SplitPlan, out_dir: Path, source_split: str) -> None:
    """Write the planned images as PNGs under `out_dir/<class>/`."""
    import pyarrow.parquet as pq

    # Imported here: it pulls in torch, and the module must stay torch-free
    # because process-pool workers re-import the entry module.
    from nn.image_model import PREPROCESS_SIZE, resize_short_side

    if out_dir.exists():
        shutil.rmtree(out_dir)
    for name in DOCUMENT_CLASSES:
        (out_dir / name).mkdir(parents=True)

    offset = 0
    for path, size in zip(plan.files, plan.file_sizes, strict=True):
        local = [i for i in range(size) if i + offset in plan.wanted]
        if local:
            images = pq.read_table(path, columns=["image"]).column("image").take(local)
            for i, cell in zip(local, images.to_pylist(), strict=True):
                row = i + offset
                with Image.open(io.BytesIO(cell["bytes"])) as image:
                    resized = resize_short_side(image, PREPROCESS_SIZE)
                label = DOCUMENT_CLASSES[plan.wanted[row]]
                resized.save(out_dir / label / f"{source_split}_{row:06d}.png")
        offset += size


def prepare_documents(
    dest: Path,
    per_class: dict[str, int],
    *,
    source: Path = RVL_CDIP_DIR,
    seed: int = RANDOM_STATE,
) -> Path:
    """Subsample the mirror and write `dest/{train,val,test}/<class>/*.png`.

    Each output split is drawn from the matching source split after duplicate
    pages are removed (see `_excluded_rows`), so no image is in two splits.
    Every split is planned before any is written, so a count that cannot be met
    leaves the existing tree untouched. Existing split folders are then
    replaced, which keeps a rerun with smaller counts from leaving stale images
    behind.

    Args:
        dest: Root of the processed tree.
        per_class: Images per class for each of `train`, `val` and `test`.
        source: Folder holding the mirror's parquet files.
        seed: Seed for the per-class selection.

    Returns:
        `dest`.

    Raises:
        ValueError: When a split holds fewer images of a class than requested.
    """
    logger.info("Hashing source images to find duplicates ...")
    excluded = _excluded_rows(source)
    logger.info(
        "Excluded duplicates: %s",
        {split: len(rows) for split, rows in sorted(excluded.items())},
    )
    plans = {
        split: _plan_split(
            source,
            SOURCE_SPLITS[split],
            count,
            seed,
            excluded.get(SOURCE_SPLITS[split], set()),
            split,
        )
        for split, count in per_class.items()
    }
    for split, plan in plans.items():
        logger.info("Writing %s: %d images per class ...", split, per_class[split])
        _write_split(plan, dest / split, SOURCE_SPLITS[split])
    return dest


def _fetch(name: str, expected: str, dest: Path, base: str) -> None:
    """Download one parquet file unless it is present with the pinned hash.

    Raises:
        OSError: When the download does not have the pinned SHA-256; the
            target is left untouched.
    """
    target = dest / name
    if target.exists() and sha256_file(target) == expected:
        logger.info("Already present: %s", name)
        return
    logger.info("Downloading %s ...", name)
    partial = target.with_suffix(".part")
    with urllib.request.urlopen(
        f"{base}/data/{name}", timeout=DOWNLOAD_TIMEOUT
    ) as response:
        with partial.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024**2)
    actual = sha256_file(partial)
    if actual != expected:
        partial.unlink()
        raise OSError(f"{name}: expected sha256 {expected}, got {actual}")
    partial.replace(target)


def download(dest: Path = RVL_CDIP_DIR, workers: int = 4) -> Path:
    """Download the mirror's parquet files at the pinned revision.

    A file already present with the pinned SHA-256 is not fetched again. The
    files are fetched in a thread pool: the time goes to the network, not to
    Python.

    Args:
        dest: Folder for the parquet files.
        workers: Files fetched at once.

    Returns:
        `dest`.

    Raises:
        ValueError: When `dest` holds parquet files of another revision, which
            `prepare_documents` would otherwise read as extra shards.
        OSError: When a downloaded file does not have the pinned SHA-256,
            raised after the other files finish; that target is left
            untouched.
    """
    dest.mkdir(parents=True, exist_ok=True)
    unknown = sorted(
        p.name for p in dest.glob("*.parquet") if p.name not in PARQUET_FILES
    )
    if unknown:
        raise ValueError(
            f"Remove parquet files not in this revision from {dest}: {unknown}"
        )
    base = f"https://huggingface.co/datasets/{HF_REPOSITORY}/resolve/{HF_REVISION}"
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_fetch, name, expected, dest, base)
            for name, expected in PARQUET_FILES.items()
        ]
    for future in futures:
        future.result()
    return dest


def count_documents(root: Path = DOCUMENTS_DIR) -> dict[str, dict[str, int]]:
    """Count PNGs per split and class under a processed tree."""
    counts: dict[str, dict[str, int]] = defaultdict(dict)
    for split in SOURCE_SPLITS:
        for name in DOCUMENT_CLASSES:
            counts[split][name] = len(list((root / split / name).glob("*.png")))
    return dict(counts)


def main() -> None:
    """CLI entry point: download, preprocess, then report the counts."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    prepare_documents(DOCUMENTS_DIR, PER_CLASS, source=download())
    for split, per_label in count_documents().items():
        print(f"{split}: {sum(per_label.values())} images, {per_label}")


if __name__ == "__main__":
    sys.exit(main())
