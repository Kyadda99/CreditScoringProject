from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from PIL import Image

from config import DOCUMENT_MODEL_FILENAME, TEXT_MODEL_FILENAME
from neural.conftest import DOCUMENT_CLASSES, TEXT_CLASSES, TEXT_MAX_LEN, TEXT_TOKENS
from nn.artifact import load_nn_bundle
from nn.inference import (
    DocumentClassifier,
    Prediction,
    TextClassifier,
    load_classifiers,
)
from nn.text_data import clean_description
from nn.tokenizer import Vocabulary, pad_batch

RAW = "Borrower added on 01/02/13 > Pay my <br> credit CARD"


def _sums_to_one(prediction: Prediction) -> bool:
    return abs(sum(prediction.probabilities.values()) - 1.0) < 1e-5


def test_text_probabilities_sum_to_one_and_labels_come_from_metadata(
    model_dir: Path,
) -> None:
    classifier = TextClassifier.from_artifact(model_dir / TEXT_MODEL_FILENAME)
    prediction = classifier.predict(b"pay off my credit card")
    assert _sums_to_one(prediction)
    assert list(prediction.probabilities) == TEXT_CLASSES
    assert prediction.label in TEXT_CLASSES
    assert prediction.confidence == max(prediction.probabilities.values())
    assert prediction.label == max(
        prediction.probabilities, key=prediction.probabilities.get
    )


def test_text_uses_the_stored_vocab_and_cleaner(
    model_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = model_dir / TEXT_MODEL_FILENAME
    classifier = TextClassifier.from_artifact(path)
    seen: list[torch.Tensor] = []
    forward = classifier.model.forward

    def spy(token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        seen.append(token_ids)
        return forward(token_ids, lengths)

    monkeypatch.setattr(classifier.model, "forward", spy)
    classifier.predict(RAW.encode("utf-8"))

    _, metadata = load_nn_bundle(path)
    stored = Vocabulary.from_dict(metadata["vocab"])
    expected, _ = pad_batch([stored.encode(clean_description(RAW), TEXT_MAX_LEN)])
    assert torch.equal(seen[0], expected)
    # The round trip keeps the training ids: PAD 0, UNK 1, words from 2.
    original = Vocabulary(TEXT_TOKENS)
    sample = clean_description(RAW)
    assert classifier.vocab.encode(sample, TEXT_MAX_LEN) == original.encode(
        sample, TEXT_MAX_LEN
    )
    # "pay my credit card": pay=5, my is unseen (UNK=1), credit=4, card=3.
    assert expected.tolist() == [[5, 1, 4, 3]]


def test_text_prediction_is_deterministic(model_dir: Path) -> None:
    classifier = TextClassifier.from_artifact(model_dir / TEXT_MODEL_FILENAME)
    assert classifier.predict(b"car loan") == classifier.predict(b"car loan")


def test_markup_only_text_still_predicts(model_dir: Path) -> None:
    classifier = TextClassifier.from_artifact(model_dir / TEXT_MODEL_FILENAME)
    assert _sums_to_one(classifier.predict(b"<br>"))


def test_document_probabilities_sum_to_one(
    model_dir: Path, image_bytes: Callable[..., bytes]
) -> None:
    classifier = DocumentClassifier.from_artifact(model_dir / DOCUMENT_MODEL_FILENAME)
    prediction = classifier.predict(image_bytes())
    assert _sums_to_one(prediction)
    assert list(prediction.probabilities) == DOCUMENT_CLASSES
    assert prediction.confidence == max(prediction.probabilities.values())


@pytest.mark.parametrize("mode", ["RGB", "P", "1"])
def test_document_accepts_other_image_modes(
    model_dir: Path, image_bytes: Callable[..., bytes], mode: str
) -> None:
    classifier = DocumentClassifier.from_artifact(model_dir / DOCUMENT_MODEL_FILENAME)
    assert _sums_to_one(classifier.predict(image_bytes(mode=mode)))


def test_wrong_kind_rejected(model_dir: Path) -> None:
    with pytest.raises(ValueError, match="document"):
        TextClassifier.from_artifact(model_dir / DOCUMENT_MODEL_FILENAME)
    with pytest.raises(ValueError, match="text"):
        DocumentClassifier.from_artifact(model_dir / TEXT_MODEL_FILENAME)


def test_missing_artifact_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_classifiers(tmp_path / "empty")


def test_load_classifiers_returns_both_kinds(model_dir: Path) -> None:
    classifiers = load_classifiers(model_dir)
    assert set(classifiers) == {"text", "document"}
    assert all(classifier.kind == kind for kind, classifier in classifiers.items())


def test_prediction_to_dict_is_json_ready(model_dir: Path) -> None:
    classifier = TextClassifier.from_artifact(model_dir / TEXT_MODEL_FILENAME)
    data = classifier.predict(b"car").to_dict()
    assert set(data) == {"label", "confidence", "probabilities"}
    assert isinstance(data["confidence"], float)


def test_document_input_size_follows_the_bundle(
    tmp_path: Path,
    image_bytes: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nn.artifact import save_nn_bundle
    from nn.image_model import build_document_cnn

    path = tmp_path / DOCUMENT_MODEL_FILENAME
    metadata = {
        "kind": "document",
        "classes": DOCUMENT_CLASSES,
        "image_size": 128,
        "arch": "resnet18",
    }
    save_nn_bundle(path, build_document_cnn(3, pretrained=False), metadata)
    classifier = DocumentClassifier.from_artifact(path)
    shapes: list[tuple[int, ...]] = []
    forward = classifier.model.forward

    def spy(batch: torch.Tensor) -> torch.Tensor:
        shapes.append(tuple(batch.shape))
        return forward(batch)

    monkeypatch.setattr(classifier.model, "forward", spy)
    classifier.predict(image_bytes())
    assert shapes == [(1, 3, 128, 128)]


def test_non_resnet_document_bundle_rejected(tmp_path: Path) -> None:
    from nn.artifact import save_nn_bundle
    from nn.image_model import build_document_cnn

    path = tmp_path / DOCUMENT_MODEL_FILENAME
    metadata = {
        "kind": "document",
        "classes": DOCUMENT_CLASSES,
        "image_size": 224,
        "arch": "vgg",
    }
    save_nn_bundle(path, build_document_cnn(3, pretrained=False), metadata)
    with pytest.raises(ValueError, match="resnet18"):
        DocumentClassifier.from_artifact(path)


def _page() -> Image.Image:
    from PIL import Image, ImageDraw

    page = Image.new("L", (64, 48), 255)
    ImageDraw.Draw(page).rectangle((8, 8, 40, 20), fill=0)
    return page


def _png(image: Image.Image, **save: object) -> bytes:
    import io

    buffer = io.BytesIO()
    image.save(buffer, format="PNG", **save)
    return buffer.getvalue()


def _assert_same(a: Prediction, b: Prediction) -> None:
    assert a.label == b.label
    for name, value in a.probabilities.items():
        assert abs(value - b.probabilities[name]) < 1e-5


def test_document_thin_strip_is_refused_before_resizing(
    model_dir: Path, image_bytes: Callable[..., bytes]
) -> None:
    classifier = DocumentClassifier.from_artifact(model_dir / DOCUMENT_MODEL_FILENAME)
    with pytest.raises(ValueError, match="aspect"):
        classifier.predict(image_bytes(size=(1, 8000)))


def test_document_exif_orientation_is_applied(model_dir: Path) -> None:
    from PIL import Image

    classifier = DocumentClassifier.from_artifact(model_dir / DOCUMENT_MODEL_FILENAME)
    page = _page()
    stored = page.transpose(Image.Transpose.ROTATE_90)
    exif = Image.Exif()
    exif[0x0112] = 6
    _assert_same(
        classifier.predict(_png(stored, exif=exif)), classifier.predict(_png(page))
    )


def test_document_transparent_background_reads_as_white(model_dir: Path) -> None:
    from PIL import Image

    classifier = DocumentClassifier.from_artifact(model_dir / DOCUMENT_MODEL_FILENAME)
    page = _page()
    ink = page.point(lambda value: 255 - value)
    rgba = Image.new("RGBA", page.size, (0, 0, 0, 0))
    rgba.putalpha(ink)
    _assert_same(classifier.predict(_png(rgba)), classifier.predict(_png(page)))


def test_text_bundle_with_mismatched_classes_is_rejected(tmp_path: Path) -> None:
    from nn.artifact import save_nn_bundle
    from nn.text_model import TextLSTMClassifier

    vocab = Vocabulary(TEXT_TOKENS)
    hyperparameters = {
        "vocab_size": len(vocab),
        "embed_dim": 8,
        "hidden_dim": 8,
        "num_classes": 3,
        "dropout": 0.0,
        "bidirectional": True,
    }
    path = tmp_path / TEXT_MODEL_FILENAME
    save_nn_bundle(
        path,
        TextLSTMClassifier(**hyperparameters),
        {
            "kind": "text",
            "classes": ["only", "two"],
            "vocab": vocab.to_dict(),
            "max_len": TEXT_MAX_LEN,
            "hyperparameters": hyperparameters,
        },
    )
    with pytest.raises(ValueError, match="classes"):
        TextClassifier.from_artifact(path)


def test_bundle_without_num_layers_still_loads(model_dir: Path) -> None:
    _, metadata = load_nn_bundle(model_dir / TEXT_MODEL_FILENAME)
    assert "num_layers" not in metadata["hyperparameters"]
    classifier = TextClassifier.from_artifact(model_dir / TEXT_MODEL_FILENAME)
    assert classifier.model.lstm.num_layers == 1
    assert _sums_to_one(classifier.predict(b"pay my credit card"))
