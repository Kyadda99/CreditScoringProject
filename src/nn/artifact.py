"""Model bundles: a state dict plus the metadata needed to rebuild and use it.

A bundle holds tensors and JSON-compatible values only, so it loads with
`torch.load(..., weights_only=True)`, which refuses to run pickled code from
the file. Serving rebuilds the architecture from the metadata and loads the
weights into it; no pretrained weights are downloaded.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from artifact import write_atomically
from config import DOCUMENT_MODEL_FILENAME, TEXT_MODEL_FILENAME

logger = logging.getLogger(__name__)

_KEYS = frozenset({"state_dict", "metadata"})
_TRAINING_COMMANDS = {
    TEXT_MODEL_FILENAME: "uv run cs-train-text",
    DOCUMENT_MODEL_FILENAME: "uv run cs-train-documents",
}


def save_nn_bundle(path: Path, model: nn.Module, metadata: dict[str, Any]) -> None:
    """Write `{"state_dict", "metadata"}` to `path`.

    Args:
        path: Destination; parent directories are created.
        model: Model whose weights are saved, moved to the CPU first.
        metadata: JSON-compatible values with at least `kind`. It is stored
            as its JSON round trip, so tuples come back as lists.
            `torch_version` and `trained_at` are added unless present.

    Raises:
        TypeError: When `metadata` holds a value JSON cannot represent;
            such a value would not load under `weights_only=True`.
        ValueError: When `metadata` has no `kind`.
    """
    if "kind" not in metadata:
        raise ValueError("bundle metadata needs a 'kind'")
    # A str subclass such as torch.__version__ passes json.dumps but is
    # refused by weights_only loading; the round trip turns it into str.
    metadata = json.loads(
        json.dumps(
            {
                "torch_version": str(torch.__version__),
                "trained_at": datetime.now(UTC).isoformat(),
                **metadata,
            }
        )
    )
    state_dict = {
        name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
    }
    payload = {"state_dict": state_dict, "metadata": metadata}
    write_atomically(path, lambda target: torch.save(payload, target))


def load_nn_bundle(path: Path) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """Read a bundle written by `save_nn_bundle`, onto the CPU.

    Returns:
        `(state_dict, metadata)`.

    Raises:
        FileNotFoundError: When `path` does not exist.
        ValueError: When the file is not a bundle.
    """
    if not path.is_file():
        command = _TRAINING_COMMANDS.get(
            path.name, "uv run cs-train-text or uv run cs-train-documents"
        )
        raise FileNotFoundError(
            f"model bundle not found: {path}\nTrain it first: {command}"
        )
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict) or set(raw) != _KEYS:
        raise ValueError(f"{path} is not a model bundle")
    metadata = raw["metadata"]
    # Training runs the CUDA build and serving the CPU build of one release;
    # a different release is the first thing to check on odd predictions.
    trained_with = str(metadata.get("torch_version", "")).split("+")[0]
    running = str(torch.__version__).split("+")[0]
    if trained_with and trained_with != running:
        logger.warning(
            "Bundle %s was saved with torch %s and is loaded with %s.",
            path,
            metadata["torch_version"],
            torch.__version__,
        )
    return raw["state_dict"], metadata
