"""ONNX export of the served networks, and onnxruntime sessions to run them.

The files are written for measurement only; serving still loads the PyTorch
bundles.
"""

from __future__ import annotations

import argparse
import itertools
import logging
import statistics
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import pandas as pd
import torch
from torch import Tensor, nn

from config import (
    DESCRIPTIONS_PATH,
    DOCUMENT_MODEL_PATH,
    DOCUMENTS_DIR,
    MLFLOW_TRACKING_URI,
    NN_MODEL_DIR,
    NN_REPORT_DIR,
    TEXT_MODEL_PATH,
)
from nn.artifact import load_nn_bundle
from nn.document_training import DOCUMENT_EXPERIMENT_NAME, DocumentImages
from nn.image_model import eval_transforms, load_document_cnn
from nn.inference import TextClassifier
from nn.text_data import MIN_CLASS_COUNT, load_descriptions, split_frame
from nn.text_model import TextLSTMClassifier
from nn.text_training import TEXT_EXPERIMENT_NAME
from nn.tokenizer import pad_batch

logger = logging.getLogger(__name__)

ONNX_DIR: Path = NN_MODEL_DIR / "onnx"
CNN_ONNX_FILENAME = "document_cnn.onnx"
LSTM_ONNX_FILENAME = "text_lstm.onnx"

# One thread for both runtimes, so the numbers compare per-core cost.
BENCHMARK_THREADS = 1
# Timed calls per latency figure; enough for a stable p95.
LATENCY_REPEATS = 200
# Untimed calls first, so one-off allocation and kernel selection are excluded.
WARMUP = 20
# A typical batch for offline scoring of scanned pages.
CNN_THROUGHPUT_BATCH = 32
# Batches timed for the CNN throughput figure.
CNN_THROUGHPUT_CALLS = 5
# Pages preprocessed for the CNN latency, spread evenly over all classes.
BENCHMARK_PAGES = 64
# Texts scored one by one, as the service does, for the LSTM throughput.
LSTM_THROUGHPUT_TEXTS = 2000

BENCHMARK_COLUMNS = [
    "model",
    "runtime",
    "file_mb",
    "latency_median_ms",
    "latency_p95_ms",
    "throughput_per_s",
    "max_abs_diff",
    "argmax_agreement",
    "threads",
]


def export_document_cnn(model: nn.Module, image_size: int, path: Path) -> Path:
    """Write the CNN as ONNX with input `images` [B, 3, S, S] and output `logits`.

    Args:
        model: The document network; exported in eval mode on the CPU.
        image_size: Side `S` of the square input the network was trained on.
        path: Destination; parent directories are created.

    Returns:
        `path`.
    """
    model = model.cpu().eval()
    example = torch.zeros(2, 3, image_size, image_size)
    batch = torch.export.Dim("batch", min=1)
    program = torch.onnx.export(
        model,
        (example,),
        dynamo=True,
        verbose=False,
        input_names=["images"],
        output_names=["logits"],
        dynamic_shapes=({0: batch},),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    program.save(str(path))
    return path


def onnx_session(path: Path, threads: int) -> onnxruntime.InferenceSession:
    """An onnxruntime CPU session limited to `threads` threads."""
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = threads
    return onnxruntime.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )


def run_onnx(
    session: onnxruntime.InferenceSession, inputs: dict[str, np.ndarray]
) -> np.ndarray:
    """The session's first output for `inputs`."""
    return session.run(None, inputs)[0]


class UnpackedTextLSTM(nn.Module):
    """A `TextLSTMClassifier` for one unpadded text, without sequence packing.

    Packing has no ONNX form, and for a single text with no padding the LSTM
    reads the same steps either way, so the logits are the packed model's.
    The modules are shared with the wrapped model, not copied.
    """

    def __init__(self, model: TextLSTMClassifier) -> None:
        """Wrap `model`, which should be in eval mode."""
        super().__init__()
        self.model = model

    def forward(self, token_ids: Tensor) -> Tensor:
        """Map `[1, T]` token ids to `[1, C]` logits."""
        model = self.model
        _, (hidden, _) = model.lstm(model.embed_dropout(model.embedding(token_ids)))
        top = hidden[-model.directions :]
        features = top.permute(1, 0, 2).reshape(top.shape[1], -1)
        return model.head(model.dropout(features))


LSTM_BATCHED = False
"""Whether the exported LSTM takes a padded batch; it takes one text."""


def export_text_lstm(model: TextLSTMClassifier, path: Path) -> Path:
    """Write the LSTM as ONNX with input `token_ids` [1, T] and output `logits`.

    The TorchScript exporter is used: the dynamo exporter fixes the length of
    every LSTM exported after the first one in a process.

    Args:
        model: The text network; exported in eval mode on the CPU.
        path: Destination; parent directories are created.

    Returns:
        `path`.
    """
    wrapper = UnpackedTextLSTM(model.cpu().eval()).eval()
    example = torch.tensor([[2, 3, 4]])
    path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(
            wrapper,
            (example,),
            str(path),
            dynamo=False,
            input_names=["token_ids"],
            output_names=["logits"],
            dynamic_axes={"token_ids": {1: "length"}},
        )
    return path


def lstm_onnx_inputs(token_ids: Tensor, lengths: Tensor) -> dict[str, np.ndarray]:
    """The exported LSTM's input for one text, padding removed.

    Raises:
        ValueError: When the batch holds more than one text.
    """
    if token_ids.shape[0] != 1:
        raise ValueError(
            f"the exported LSTM takes one text, got a batch of {token_ids.shape[0]}"
        )
    length = int(lengths[0])
    return {"token_ids": token_ids[:, :length].numpy().astype(np.int64)}


@dataclass(frozen=True)
class LatencyStats:
    """Wall-clock latency of one call, in milliseconds."""

    median_ms: float
    p95_ms: float


def measure_latency(
    call: Callable[[], object], repeats: int = LATENCY_REPEATS, warmup: int = WARMUP
) -> LatencyStats:
    """Time `repeats` calls of `call` after `warmup` untimed ones."""
    for _ in range(warmup):
        call()
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        timings.append((time.perf_counter() - start) * 1000)
    return LatencyStats(
        median_ms=statistics.median(timings),
        p95_ms=float(np.percentile(timings, 95)),
    )


def measure_throughput(
    call: Callable[[], object], items_per_call: int, calls: int
) -> float:
    """Items per second over `calls` consecutive calls."""
    start = time.perf_counter()
    for _ in range(calls):
        call()
    return items_per_call * calls / (time.perf_counter() - start)


def _cycle(fn: Callable[[object], object], inputs: Sequence[object]) -> Callable:
    """A no-argument call that applies `fn` to the next input, round robin."""
    items = itertools.cycle(inputs)
    return lambda: fn(next(items))


def _file_mb(path: Path) -> float:
    return path.stat().st_size / 1e6


def _parity(reference: np.ndarray, exported: np.ndarray) -> tuple[float, float]:
    """Largest absolute logit difference, and the share of equal predicted classes."""
    agreement = (reference.argmax(axis=1) == exported.argmax(axis=1)).mean()
    return float(np.abs(reference - exported).max()), float(agreement)


def _rows(
    model: str,
    files: tuple[Path, Path],
    latencies: tuple[LatencyStats, LatencyStats],
    throughputs: tuple[float, float],
    parity: tuple[float, float],
    threads: int,
) -> list[dict[str, object]]:
    """One row per runtime; the PyTorch row is the parity reference."""
    return [
        {
            "model": model,
            "runtime": runtime,
            "file_mb": _file_mb(path),
            "latency_median_ms": latency.median_ms,
            "latency_p95_ms": latency.p95_ms,
            "throughput_per_s": throughput,
            "max_abs_diff": diff,
            "argmax_agreement": agreement,
            "threads": threads,
        }
        for runtime, path, latency, throughput, (diff, agreement) in zip(
            ("pytorch", "onnx"),
            files,
            latencies,
            throughputs,
            ((0.0, 1.0), parity),
            strict=True,
        )
    ]


def _benchmark_lstm(
    bundle: Path,
    texts: Sequence[str],
    out_dir: Path,
    threads: int,
    repeats: int,
    warmup: int,
) -> tuple[list[dict[str, object]], Path]:
    classifier = TextClassifier.from_artifact(bundle)
    path = export_text_lstm(classifier.model, out_dir / LSTM_ONNX_FILENAME)
    session = onnx_session(path, threads)
    encoded = [
        pad_batch([classifier.vocab.encode(text, classifier.max_len)])
        for text in texts[:LSTM_THROUGHPUT_TEXTS]
    ]
    onnx_inputs = [lstm_onnx_inputs(ids, lengths) for ids, lengths in encoded]

    def torch_call(item: tuple[Tensor, Tensor]) -> np.ndarray:
        with torch.inference_mode():
            return classifier.model(*item).numpy()

    def onnx_call(inputs: dict[str, np.ndarray]) -> np.ndarray:
        return run_onnx(session, inputs)

    parity = _parity(
        np.concatenate([torch_call(item) for item in encoded]),
        np.concatenate([onnx_call(inputs) for inputs in onnx_inputs]),
    )
    latencies = (
        measure_latency(_cycle(torch_call, encoded), repeats, warmup),
        measure_latency(_cycle(onnx_call, onnx_inputs), repeats, warmup),
    )
    throughputs = (
        measure_throughput(_cycle(torch_call, encoded), 1, len(encoded)),
        measure_throughput(_cycle(onnx_call, onnx_inputs), 1, len(encoded)),
    )
    rows = _rows("text_lstm", (bundle, path), latencies, throughputs, parity, threads)
    return rows, path


def _benchmark_cnn(
    bundle: Path,
    documents: Path,
    out_dir: Path,
    threads: int,
    repeats: int,
    warmup: int,
) -> tuple[list[dict[str, object]], Path]:
    state_dict, metadata = load_nn_bundle(bundle)
    model = load_document_cnn(state_dict, metadata)
    image_size = int(metadata["image_size"])
    path = export_document_cnn(model, image_size, out_dir / CNN_ONNX_FILENAME)
    session = onnx_session(path, threads)
    pages = DocumentImages(documents / "test", eval_transforms(image_size))
    picks = np.linspace(0, len(pages) - 1, min(BENCHMARK_PAGES, len(pages)))
    images = torch.stack([pages[int(i)][0] for i in np.unique(picks.astype(int))])
    singles = list(images.split(1))
    batch = images[:CNN_THROUGHPUT_BATCH]

    def torch_call(x: Tensor) -> np.ndarray:
        with torch.inference_mode():
            return model(x).numpy()

    def onnx_call(x: Tensor) -> np.ndarray:
        return run_onnx(session, {"images": x.numpy()})

    parity = _parity(torch_call(images), onnx_call(images))
    latencies = (
        measure_latency(_cycle(torch_call, singles), repeats, warmup),
        measure_latency(_cycle(onnx_call, singles), repeats, warmup),
    )
    throughputs = tuple(
        measure_throughput(lambda f=f: f(batch), len(batch), CNN_THROUGHPUT_CALLS)
        for f in (torch_call, onnx_call)
    )
    rows = _rows(
        "document_cnn", (bundle, path), latencies, throughputs, parity, threads
    )
    return rows, path


def _log_run(
    rows: list[dict[str, object]], path: Path, report_path: Path, repeats: int
) -> None:
    import mlflow

    mlflow.log_params(
        {
            "threads": rows[0]["threads"],
            "repeats": repeats,
            "opset": onnx.load(str(path)).opset_import[0].version,
            "export_path": str(path),
        }
    )
    for row in rows:
        prefix = f"{row['runtime']}_"
        mlflow.log_metrics(
            {
                prefix + key: float(row[key])
                for key in (
                    "file_mb",
                    "latency_median_ms",
                    "latency_p95_ms",
                    "throughput_per_s",
                    "max_abs_diff",
                    "argmax_agreement",
                )
            }
        )
    mlflow.log_artifact(str(report_path))


def run_export(
    text_bundle: Path = TEXT_MODEL_PATH,
    document_bundle: Path = DOCUMENT_MODEL_PATH,
    data: Path = DESCRIPTIONS_PATH,
    documents: Path = DOCUMENTS_DIR,
    out_dir: Path = ONNX_DIR,
    report_path: Path = NN_REPORT_DIR / "onnx_benchmark.csv",
    threads: int = BENCHMARK_THREADS,
    track: bool = True,
    *,
    min_class_count: int = MIN_CLASS_COUNT,
    repeats: int = LATENCY_REPEATS,
    warmup: int = WARMUP,
) -> pd.DataFrame:
    """Export both networks, check parity and time PyTorch against onnxruntime.

    Inputs are the test texts and test pages, preprocessed before any timing.
    The bundles are only read.

    Returns:
        The table written to `report_path`, columns `BENCHMARK_COLUMNS`.
    """
    texts = split_frame(load_descriptions(data, min_class_count=min_class_count))[
        "test"
    ]["text"].tolist()
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        lstm_rows, lstm_path = _benchmark_lstm(
            text_bundle, texts, out_dir, threads, repeats, warmup
        )
        cnn_rows, cnn_path = _benchmark_cnn(
            document_bundle, documents, out_dir, threads, repeats, warmup
        )
    finally:
        torch.set_num_threads(previous_threads)
    table = pd.DataFrame(lstm_rows + cnn_rows, columns=BENCHMARK_COLUMNS)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(report_path, index=False)
    logger.info("ONNX benchmark:\n%s", table.to_string(index=False))
    if track:
        import mlflow

        for experiment, run_name, rows, path in (
            (TEXT_EXPERIMENT_NAME, "lstm_onnx", lstm_rows, lstm_path),
            (DOCUMENT_EXPERIMENT_NAME, "cnn_onnx", cnn_rows, cnn_path),
        ):
            mlflow.set_experiment(experiment)
            with mlflow.start_run(run_name=run_name):
                _log_run(rows, path, report_path, repeats)
    return table


def build_parser() -> argparse.ArgumentParser:
    """CLI for `cs-nn-export`."""
    parser = argparse.ArgumentParser(
        description="Export the served networks to ONNX and benchmark them on CPU."
    )
    parser.add_argument("--text-bundle", type=Path, default=TEXT_MODEL_PATH)
    parser.add_argument("--document-bundle", type=Path, default=DOCUMENT_MODEL_PATH)
    parser.add_argument("--data", type=Path, default=DESCRIPTIONS_PATH)
    parser.add_argument("--min-class-count", type=int, default=MIN_CLASS_COUNT)
    parser.add_argument("--documents", type=Path, default=DOCUMENTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=ONNX_DIR)
    parser.add_argument(
        "--report", type=Path, default=NN_REPORT_DIR / "onnx_benchmark.csv"
    )
    parser.add_argument("--threads", type=int, default=BENCHMARK_THREADS)
    parser.add_argument(
        "--track",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Record the runs in MLflow; --no-track skips it.",
    )
    return parser


def cli() -> None:
    """Entry point for `uv run cs-nn-export`."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(message)s", force=True
    )
    args = build_parser().parse_args()
    if args.track:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    run_export(
        text_bundle=args.text_bundle,
        document_bundle=args.document_bundle,
        data=args.data,
        documents=args.documents,
        out_dir=args.out_dir,
        report_path=args.report,
        threads=args.threads,
        track=args.track,
        min_class_count=args.min_class_count,
    )
