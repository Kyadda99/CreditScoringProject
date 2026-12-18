"""The serving modules import nothing from the training, export or hf groups.

The nn-serve image installs the `nn` group alone, so any of these imports
would crash the API or the worker at startup.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

TRAINING_ONLY = (
    "mlflow",
    "prefect",
    "matplotlib",
    "kagglehub",
    "optuna",
    "onnx",
    "onnxruntime",
    "onnxscript",
    "transformers",
    "tokenizers",
    "huggingface_hub",
    "sacrebleu",
    "rouge_score",
)


@pytest.mark.parametrize(
    "module", ["nn_service.app", "nn_service.worker", "nn.inference"]
)
def test_serving_modules_import_no_training_libraries(module: str) -> None:
    code = (
        f"import sys, {module}; "
        f"print(sorted(m for m in {TRAINING_ONLY!r} if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"
