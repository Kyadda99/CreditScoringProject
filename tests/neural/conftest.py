"""Collection rules and shared fixtures for the neural-network tests.

The stack jobs install without the `nn` group, and pytest imports every test
module before `-m integration` filters them, so without torch these modules
would fail at collection and abort the run. The fixtures import torch lazily
for the same reason.
"""

from __future__ import annotations

import io
from collections.abc import Callable
from pathlib import Path

import pytest

try:
    import torch  # noqa: F401
except ImportError:
    collect_ignore_glob = ["test_*.py"]

TEXT_CLASSES = ["car", "credit_card", "debt_consolidation"]
TEXT_TOKENS = ["loan", "card", "credit", "pay", "car"]
TEXT_MAX_LEN = 16
DOCUMENT_CLASSES = ["form", "invoice", "letter"]


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A directory holding tiny text and document bundles with random weights."""
    import torch

    from config import DOCUMENT_MODEL_FILENAME, TEXT_MODEL_FILENAME
    from nn.artifact import save_nn_bundle
    from nn.image_model import build_document_cnn
    from nn.text_model import TextLSTMClassifier
    from nn.tokenizer import Vocabulary

    directory = tmp_path_factory.mktemp("nn_models")
    torch.manual_seed(0)
    vocab = Vocabulary(TEXT_TOKENS)
    hyperparameters = {
        "vocab_size": len(vocab),
        "embed_dim": 8,
        "hidden_dim": 8,
        "num_classes": len(TEXT_CLASSES),
        "dropout": 0.0,
        "bidirectional": True,
    }
    save_nn_bundle(
        directory / TEXT_MODEL_FILENAME,
        TextLSTMClassifier(**hyperparameters),
        {
            "kind": "text",
            "classes": TEXT_CLASSES,
            "vocab": vocab.to_dict(),
            "max_len": TEXT_MAX_LEN,
            "hyperparameters": hyperparameters,
        },
    )
    save_nn_bundle(
        directory / DOCUMENT_MODEL_FILENAME,
        build_document_cnn(len(DOCUMENT_CLASSES), pretrained=False),
        {
            "kind": "document",
            "classes": DOCUMENT_CLASSES,
            "image_size": 224,
            "arch": "resnet18",
        },
    )
    return directory


@pytest.fixture
def image_bytes() -> Callable[..., bytes]:
    """Factory encoding a small page-like image in a given mode and format."""
    from PIL import Image, ImageDraw

    def make(
        mode: str = "L", fmt: str = "PNG", size: tuple[int, int] = (64, 48)
    ) -> bytes:
        image = Image.new("L", size, 255)
        ImageDraw.Draw(image).rectangle((8, 8, 40, 20), fill=0)
        buffer = io.BytesIO()
        image.convert(mode).save(buffer, format=fmt)
        return buffer.getvalue()

    return make


WORD_TOKENS = [
    "<pad>",
    "</s>",
    "<unk>",
    "i",
    "need",
    "loan",
    "to",
    "pay",
    "off",
    "my",
    "credit",
    "card",
    "debt",
    "consolidation",
    "car",
    "wedding",
]


@pytest.fixture
def word_tokenizer() -> object:
    """A whitespace word tokenizer shaped like T5's: pad 0, `</s>` 1 appended."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.processors import TemplateProcessing
    from transformers import PreTrainedTokenizerFast

    vocab = {token: index for index, token in enumerate(WORD_TOKENS)}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = TemplateProcessing(
        single="$A </s>", special_tokens=[("</s>", vocab["</s>"])]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        eos_token="</s>",
        unk_token="<unk>",
    )
