"""Layout detection on document pages: selection, boxes, drawings and counts."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

from nn.layout_detection import (
    LABEL_COLOURS,
    LAYOUT_REPORT_DIR,
    SCORE_THRESHOLD,
    Detection,
    build_parser,
    count_regions,
    draw_detections,
    load_detector,
    load_original_pages,
    run_layout_detection,
    select_pages,
    to_detections,
)


def _documents(root: Path, per_class: dict[str, list[int]]) -> Path:
    for name, rows in per_class.items():
        folder = root / "test" / name
        folder.mkdir(parents=True)
        for row in rows:
            Image.new("L", (8, 10), 255).save(folder / f"test_{row:06d}.png")
    return root


def _png(size: tuple[int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("L", size, 200).save(buffer, format="PNG")
    return buffer.getvalue()


def _parquet(path: Path, sizes: list[tuple[int, int]]) -> Path:
    cells = [{"bytes": _png(size), "path": None} for size in sizes]
    pq.write_table(pa.table({"image": cells, "label": list(range(len(sizes)))}), path)
    return path


def test_select_pages_is_deterministic_and_parses_rows(tmp_path: Path) -> None:
    root = _documents(tmp_path, {"form": [3, 7, 11], "letter": [2, 5, 9]})

    first = select_pages(root, ["form", "letter"], per_class=2)

    assert first == select_pages(root, ["form", "letter"], per_class=2)
    assert [name for name, _ in first] == ["form", "form", "letter", "letter"]
    assert {row for name, row in first if name == "form"} <= {3, 7, 11}
    assert {row for name, row in first if name == "letter"} <= {2, 5, 9}
    assert all(isinstance(row, int) for _, row in first)


def test_select_pages_rejects_a_short_class(tmp_path: Path) -> None:
    root = _documents(tmp_path, {"form": [1, 2], "letter": [4]})

    with pytest.raises(ValueError, match="letter"):
        select_pages(root, ["form", "letter"], per_class=2)


def test_load_original_pages_reads_requested_rows(tmp_path: Path) -> None:
    sizes = [(10, 12), (20, 22), (30, 32), (40, 42), (50, 52)]
    path = _parquet(tmp_path / "test.parquet", sizes)

    pages = load_original_pages(path, [3, 1])

    assert set(pages) == {1, 3}
    assert pages[1].size == (20, 22)
    assert pages[3].size == (40, 42)


def test_to_detections_maps_labels_and_sorts_by_score() -> None:
    result = {
        "scores": torch.tensor([0.6, 0.9]),
        "labels": torch.tensor([1, 0]),
        "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 20.0, 20.0]]),
    }

    detections = to_detections(result, {0: "text", 1: "table"})

    assert [d.label for d in detections] == ["text", "table"]
    assert detections[0].score == pytest.approx(0.9)
    assert detections[0].box == pytest.approx((5.0, 5.0, 20.0, 20.0))
    assert isinstance(detections[0].score, float)


def test_draw_detections_writes_an_rgb_png_of_the_page_size(tmp_path: Path) -> None:
    page = Image.new("L", (100, 140), 255)
    box = Detection("text", 0.9, (10.0, 20.0, 60.0, 90.0))

    path = draw_detections(page, [box], tmp_path / "page.png")

    with Image.open(path) as drawn:
        assert drawn.mode == "RGB"
        assert drawn.size == (100, 140)
        assert drawn.getpixel((10, 50)) != (255, 255, 255)
    assert page.mode == "L"


def test_draw_detections_with_no_boxes_still_writes(tmp_path: Path) -> None:
    path = draw_detections(Image.new("L", (30, 40), 255), [], tmp_path / "empty.png")

    assert path.is_file()


def test_count_regions_means_per_page_and_fills_zero() -> None:
    def det(label: str) -> Detection:
        return Detection(label, 0.9, (0.0, 0.0, 1.0, 1.0))

    pages = [
        ("form", [det("text"), det("text"), det("table")]),
        ("form", [det("text")]),
        ("letter", [det("title")]),
    ]

    counts = count_regions(pages)

    expected = pd.DataFrame(
        {"table": [0.5, 0.0], "text": [1.5, 0.0], "title": [0.0, 1.0]},
        index=pd.Index(["form", "letter"], name="document_class"),
    )
    pd.testing.assert_frame_equal(counts, expected)


def test_count_regions_keeps_a_class_with_no_boxes() -> None:
    counts = count_regions(
        [("form", []), ("letter", [Detection("text", 1.0, (0, 0, 1, 1))])]
    )

    assert counts.loc["form", "text"] == 0.0
    assert counts.loc["letter", "text"] == 1.0


class _FakeInputs(dict):
    def to(self, device: torch.device) -> _FakeInputs:
        return self


class _FakeProcessor:
    def __init__(self) -> None:
        self.modes: list[str] = []
        self.target_sizes: list[tuple[int, int]] = []

    def __call__(self, images: Image.Image, return_tensors: str) -> _FakeInputs:
        self.modes.append(images.mode)
        return _FakeInputs(pixel_values=torch.zeros(1, 3, 4, 4))

    def post_process_object_detection(
        self, outputs: object, threshold: float, target_sizes: list[tuple[int, int]]
    ) -> list[dict[str, torch.Tensor]]:
        self.target_sizes.extend(target_sizes)
        return [
            {
                "scores": torch.tensor([0.8]),
                "labels": torch.tensor([0]),
                "boxes": torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
            }
        ]


class _FakeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = type("Config", (), {"id2label": {0: "text"}})()

    def forward(self, **inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        return {}


def test_detect_converts_grayscale_to_rgb(monkeypatch: pytest.MonkeyPatch) -> None:
    transformers = pytest.importorskip("transformers")
    processor = _FakeProcessor()
    monkeypatch.setattr(
        transformers.AutoImageProcessor,
        "from_pretrained",
        lambda *args, **kwargs: processor,
    )
    model_kwargs: dict[str, object] = {}

    def fake_model(*args: object, **kwargs: object) -> _FakeModel:
        model_kwargs.update(kwargs)
        return _FakeModel()

    monkeypatch.setattr(
        transformers.AutoModelForObjectDetection, "from_pretrained", fake_model
    )

    detect = load_detector(device=torch.device("cpu"))
    detections = detect(Image.new("L", (40, 50), 255))

    assert processor.modes == ["RGB"]
    assert model_kwargs["use_kernels"] is False
    assert [tuple(size) for size in processor.target_sizes] == [(50, 40)]
    assert detections == [Detection("text", pytest.approx(0.8), (1.0, 2.0, 3.0, 4.0))]


def test_run_layout_detection_writes_pages_and_tables(tmp_path: Path) -> None:
    documents = _documents(tmp_path / "documents", {"form": [0, 2], "letter": [1, 3]})
    source = tmp_path / "parquet"
    source.mkdir()
    _parquet(source / "test-00000-of-00001-x.parquet", [(30, 40)] * 5)
    out_dir = tmp_path / "out"

    def detect(image: Image.Image) -> list[Detection]:
        return [Detection("text", 0.9, (1.0, 1.0, 5.0, 5.0))]

    counts = run_layout_detection(
        detect,
        documents,
        source,
        out_dir,
        track=False,
        classes=("form", "letter"),
        per_class=2,
    )

    assert sorted(p.name for p in out_dir.glob("*.png")) == [
        "form_000000.png",
        "form_000002.png",
        "letter_000001.png",
        "letter_000003.png",
    ]
    detections = pd.read_csv(out_dir / "detections.csv")
    assert list(detections.columns) == [
        "document_class",
        "row",
        "label",
        "score",
        "x0",
        "y0",
        "x1",
        "y1",
    ]
    assert len(detections) == 4
    assert counts["text"].tolist() == [1.0, 1.0]
    saved = pd.read_csv(out_dir / "region_counts.csv", index_col="document_class")
    pd.testing.assert_frame_equal(saved, counts)


def test_cli_parser_defaults() -> None:
    args = build_parser().parse_args([])

    assert args.track is True
    assert args.threshold == SCORE_THRESHOLD
    assert args.out_dir == LAYOUT_REPORT_DIR


def test_to_detections_keeps_the_best_label_of_a_box() -> None:
    result = {
        "scores": torch.tensor([0.6, 0.8, 0.7]),
        "labels": torch.tensor([0, 1, 0]),
        "boxes": torch.tensor(
            [[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
        ),
    }

    detections = to_detections(result, {0: "page_header", 1: "page_footer"})

    assert [(d.label, d.box) for d in detections] == [
        ("page_footer", (1.0, 2.0, 3.0, 4.0)),
        ("page_header", (5.0, 6.0, 7.0, 8.0)),
    ]


def test_every_detector_label_has_its_own_colour() -> None:
    labels = {
        "caption",
        "footnote",
        "formula",
        "list_item",
        "page_footer",
        "page_header",
        "picture",
        "section_header",
        "table",
        "text",
        "title",
        "document_index",
        "code",
        "checkbox_selected",
        "checkbox_unselected",
        "form",
        "key_value_region",
    }

    assert set(LABEL_COLOURS) == labels
    assert len(set(LABEL_COLOURS.values())) == len(labels)
