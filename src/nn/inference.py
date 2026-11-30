"""Serving-side wrappers around the saved text and document networks.

Both turn raw request bytes into a `Prediction`, preprocessing exactly as
training did: the text model with the stored vocabulary and the same
`clean_description`, the document model with `eval_transforms`. Nothing here
imports the training code, MLflow or matplotlib.
"""

from __future__ import annotations

import io
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
from PIL import Image, ImageOps

from config import (
    DOCUMENT_MAX_ASPECT_RATIO,
    DOCUMENT_MODEL_FILENAME,
    TEXT_MODEL_FILENAME,
)
from nn.artifact import load_nn_bundle
from nn.image_model import eval_transforms, load_document_cnn
from nn.text_data import clean_description
from nn.text_model import TextLSTMClassifier
from nn.tokenizer import Vocabulary, pad_batch


@dataclass(frozen=True)
class Prediction:
    """One classification.

    Attributes:
        label: Most probable class.
        confidence: Probability of `label`.
        probabilities: Probability of every class, in the model's output order.
    """

    label: str
    confidence: float
    probabilities: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable copy."""
        return asdict(self)


class Classifier(Protocol):
    """Anything the worker can hand a job's payload to."""

    kind: str

    def predict(self, payload: bytes) -> Prediction:
        """Classify one payload."""
        ...


def _prediction(logits: torch.Tensor, classes: list[str]) -> Prediction:
    probabilities = torch.softmax(logits.squeeze(0), dim=0).tolist()
    by_class = dict(zip(classes, probabilities, strict=True))
    label = max(by_class, key=by_class.__getitem__)
    return Prediction(label=label, confidence=by_class[label], probabilities=by_class)


def _load(path: Path, kind: str) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    state_dict, metadata = load_nn_bundle(path)
    if metadata.get("kind") != kind:
        raise ValueError(
            f"{path} holds a {metadata.get('kind')!r} model, expected {kind!r}."
        )
    return state_dict, metadata


class TextClassifier:
    """Loan purpose from a borrower's description."""

    kind = "text"

    def __init__(
        self,
        model: TextLSTMClassifier,
        vocab: Vocabulary,
        classes: list[str],
        max_len: int,
    ) -> None:
        """Take a loaded model and its preprocessing state.

        Args:
            model: Network in eval mode.
            vocab: Vocabulary the network was trained with.
            classes: Class names in output order.
            max_len: Token limit used in training.
        """
        self.model = model
        self.vocab = vocab
        self.classes = classes
        self.max_len = max_len

    @classmethod
    def from_artifact(cls, path: Path) -> TextClassifier:
        """Rebuild the network and its vocabulary from a saved bundle.

        Args:
            path: Bundle written by the text training flow.

        Returns:
            A ready classifier.

        Raises:
            ValueError: The bundle holds another kind of model, or its classes
                or vocabulary do not match the network's shape.
        """
        state_dict, metadata = _load(path, cls.kind)
        hyperparameters = metadata["hyperparameters"]
        vocab = Vocabulary.from_dict(metadata["vocab"])
        classes = list(metadata["classes"])
        if len(classes) != hyperparameters["num_classes"]:
            raise ValueError(
                f"{path}: {len(classes)} classes but the network has "
                f"{hyperparameters['num_classes']} outputs."
            )
        if len(vocab) != hyperparameters["vocab_size"]:
            raise ValueError(
                f"{path}: vocabulary of {len(vocab)} ids but the network "
                f"embeds {hyperparameters['vocab_size']}."
            )
        model = TextLSTMClassifier(**hyperparameters)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return cls(
            model=model,
            vocab=vocab,
            classes=classes,
            max_len=int(metadata["max_len"]),
        )

    def predict(self, payload: bytes) -> Prediction:
        """Classify UTF-8 text.

        Text that cleans to nothing encodes to the unknown token and is still
        classified.
        """
        text = clean_description(payload.decode("utf-8"))
        token_ids, lengths = pad_batch([self.vocab.encode(text, self.max_len)])
        with torch.inference_mode():
            logits = self.model(token_ids, lengths)
        return _prediction(logits, self.classes)


def _upright_on_white(image: Image.Image) -> Image.Image:
    """Apply EXIF orientation and composite any transparency onto white."""
    image = ImageOps.exif_transpose(image)
    if image.mode == "P" and "transparency" in image.info:
        image = image.convert("RGBA")
    if image.mode in ("RGBA", "LA"):
        background = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, image.convert("RGBA"))
    return image


class DocumentClassifier:
    """Document type from a scanned page."""

    kind = "document"

    def __init__(
        self, model: torch.nn.Module, classes: list[str], image_size: int
    ) -> None:
        """Take a loaded model, its class names and its input size.

        Args:
            model: Network in eval mode.
            classes: Class names in output order.
            image_size: Side of the square input the network was trained on.
        """
        self.model = model
        self.classes = classes
        self.transform = eval_transforms(image_size)

    @classmethod
    def from_artifact(cls, path: Path) -> DocumentClassifier:
        """Rebuild the network from a saved bundle without downloading weights.

        Args:
            path: Bundle written by the document training flow.

        Returns:
            A ready classifier.

        Raises:
            ValueError: The bundle is not a ResNet18 document classifier.
        """
        state_dict, metadata = load_nn_bundle(path)
        return cls(
            model=load_document_cnn(state_dict, metadata),
            classes=list(metadata["classes"]),
            image_size=int(metadata["image_size"]),
        )

    def predict(self, payload: bytes) -> Prediction:
        """Classify an encoded image (PNG, JPEG or TIFF) in any colour mode.

        The page is turned upright from its EXIF orientation and laid onto
        white where transparent; both leave the training pages unchanged.

        Raises:
            ValueError: The page is narrower than 1:`DOCUMENT_MAX_ASPECT_RATIO`.
        """
        with Image.open(io.BytesIO(payload)) as opened:
            width, height = opened.size
            if max(width, height) > DOCUMENT_MAX_ASPECT_RATIO * min(width, height):
                raise ValueError(f"page aspect ratio {width}x{height} not supported")
            image = _upright_on_white(opened)
            batch = self.transform(image).unsqueeze(0)
        with torch.inference_mode():
            logits = self.model(batch)
        return _prediction(logits, self.classes)


ARTIFACTS: tuple[tuple[type[TextClassifier | DocumentClassifier], str], ...] = (
    (TextClassifier, TEXT_MODEL_FILENAME),
    (DocumentClassifier, DOCUMENT_MODEL_FILENAME),
)
"""Each classifier with the bundle file it loads from the model directory."""


def load_classifiers(model_dir: Path) -> dict[str, Classifier]:
    """Load both networks from one directory.

    Args:
        model_dir: Directory holding both bundles.

    Returns:
        The classifiers keyed by job kind.

    Raises:
        FileNotFoundError: A bundle is missing.
    """
    return {
        cls.kind: cls.from_artifact(model_dir / filename) for cls, filename in ARTIFACTS
    }
