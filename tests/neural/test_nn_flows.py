"""Training flows: tasks, MLflow records and the CLIs."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient
from prefect.cache_policies import NO_CACHE
from prefect.testing.utilities import prefect_test_harness

from conftest import mlflow_experiment
from neural.test_document_training import write_tiny_documents
from neural.test_tabular_data import tabular_frame
from neural.test_text_training import synthetic_descriptions
from nn import flows
from nn.artifact import load_nn_bundle
from nn.document_training import (
    DOCUMENT_EXPERIMENT_NAME,
    FINETUNE_EPOCHS,
    HEAD_EPOCHS,
    NUM_WORKERS,
)
from nn.tabular_data import TABULAR_TASKS
from nn.tabular_training import MAX_EPOCHS as TABULAR_MAX_EPOCHS
from nn.tabular_training import MLPResult
from nn.text_training import TEXT_EXPERIMENT_NAME
from settings import TrainingSettings


@pytest.fixture(scope="module", autouse=True)
def prefect_harness() -> Iterator[None]:
    """Run flows against a temporary database, not the local installation."""
    with prefect_test_harness():
        yield


def test_load_task_retries() -> None:
    assert flows.load_text_task.retries >= 1


@pytest.mark.parametrize("task", ["baseline_task", "lstm_task"])
def test_training_tasks_are_never_cached(task: str) -> None:
    """Both write files and MLflow runs; a cache hit would skip them silently."""
    assert getattr(flows, task).cache_policy is NO_CACHE


def test_parser_defaults() -> None:
    args = flows.build_text_parser().parse_args([])
    assert args.epochs == flows.MAX_EPOCHS
    assert args.track is True
    assert args.output == flows.TEXT_MODEL_PATH


def test_parser_reads_overrides(tmp_path: Path) -> None:
    args = flows.build_text_parser().parse_args(
        ["--epochs", "2", "--no-track", "--output", str(tmp_path / "m.pt")]
    )
    assert args.epochs == 2
    assert args.track is False
    assert args.output == tmp_path / "m.pt"


def test_cli_logs_info_even_after_prefect_configured_logging(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    restore_root_logging: logging.Logger,
) -> None:
    """Importing Prefect leaves the root logger at WARNING; epochs must show."""
    root = restore_root_logging
    root.setLevel(logging.WARNING)
    calls: list[dict] = []
    monkeypatch.setattr(flows, "text_training_flow", lambda **kw: calls.append(kw))
    monkeypatch.setattr(
        "sys.argv", ["cs-train-text", "--epochs", "1", "--output", str(tmp_path / "m")]
    )
    flows.text_main()
    assert root.level == logging.INFO
    assert any(
        getattr(handler.formatter, "_fmt", None) == "%(levelname)s %(message)s"
        for handler in root.handlers
    )
    assert calls[0]["epochs"] == 1


@pytest.fixture
def tracking(
    mlflow_backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> str:
    monkeypatch.setattr(flows, "MLFLOW_TRACKING_URI", mlflow_backend)
    mlflow_experiment(TEXT_EXPERIMENT_NAME, tmp_path / "artifacts")
    return mlflow_backend


def test_flow_trains_both_models_and_records_them(
    tmp_path: Path, tracking: str
) -> None:
    data = tmp_path / "descriptions.csv"
    synthetic_descriptions().rename(
        columns={"text": "desc", "label": "purpose"}
    ).to_csv(data, index=False)
    output = tmp_path / "nn" / "text_lstm.pt"

    result = flows.text_training_flow(
        data_path=data,
        output=output,
        report_dir=tmp_path / "reports",
        epochs=2,
        min_class_count=10,
        track=True,
        device="cpu",
    )

    _, metadata = load_nn_bundle(output)
    assert metadata["kind"] == "text"
    assert metadata["classes"] == ["car", "credit_card", "wedding"]

    client = MlflowClient(tracking_uri=tracking)
    experiment = client.get_experiment_by_name(TEXT_EXPERIMENT_NAME)
    runs = {
        run.info.run_name: run for run in client.search_runs([experiment.experiment_id])
    }
    assert set(runs) == {"lstm", "tfidf_logreg"}
    assert runs["lstm"].info.run_id == result["lstm"]["run_id"]
    assert runs["tfidf_logreg"].info.run_id == result["baseline"]["run_id"]

    lstm_id = result["lstm"]["run_id"]
    history = client.get_metric_history(lstm_id, "val_loss")
    assert [point.step for point in history] == list(
        range(1, result["lstm"]["epochs_run"] + 1)
    )
    artifacts = {item.path for item in client.list_artifacts(lstm_id)}
    assert {
        "lstm_learning_curves.png",
        "lstm_confusion_matrix.png",
        "text_lstm.pt",
    } <= artifacts
    baseline_artifacts = {
        item.path for item in client.list_artifacts(result["baseline"]["run_id"])
    }
    assert "tfidf_logreg_confusion_matrix.png" in baseline_artifacts
    for run in runs.values():
        assert "test_macro_f1" in run.data.metrics
    # Artifacts land in the test directory, not in the repository mlruns/.
    assert list(tmp_path.glob("artifacts/*/artifacts/text_lstm.pt"))


def test_document_tasks_retry_counting_and_never_cache_training() -> None:
    assert flows.count_documents_task.retries == 2
    assert flows.document_cnn_task.cache_policy is NO_CACHE


def test_document_parser_defaults_to_the_shipped_variant() -> None:
    args = flows.build_documents_parser().parse_args([])
    assert args.pretrained is True
    assert args.augment is True
    assert args.track is True
    assert args.output is None
    assert args.head_epochs == HEAD_EPOCHS
    assert args.finetune_epochs == FINETUNE_EPOCHS
    assert args.num_workers == NUM_WORKERS


def test_document_parser_reads_ablation_flags() -> None:
    args = flows.build_documents_parser().parse_args(
        ["--no-augment", "--no-pretrained", "--num-workers", "2", "--no-track"]
    )
    assert args.augment is False
    assert args.pretrained is False
    assert args.num_workers == 2
    assert args.track is False


def test_flow_fails_clearly_without_data(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="cs-nn-download-documents"):
        flows.document_training_flow(data_dir=tmp_path, track=False)


def test_an_empty_class_folder_fails_once_without_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = write_tiny_documents(tmp_path / "documents")
    for page in (data / "val" / "memo").iterdir():
        page.unlink()
    calls: list[Path] = []
    real_count = flows.count_documents

    def counting(data_dir: Path) -> dict[str, dict[str, int]]:
        calls.append(data_dir)
        return real_count(data_dir)

    monkeypatch.setattr(flows, "count_documents", counting)

    with pytest.raises(FileNotFoundError, match="val/memo"):
        flows.document_training_flow(data_dir=data, track=False)
    assert calls == [data]


@pytest.mark.parametrize("flag", ["--head-epochs", "--finetune-epochs"])
def test_document_parser_rejects_non_positive_epochs(flag: str) -> None:
    with pytest.raises(SystemExit):
        flows.build_documents_parser().parse_args([flag, "0"])


def test_documents_main_logs_info_and_passes_the_flags(
    monkeypatch: pytest.MonkeyPatch, restore_root_logging: logging.Logger
) -> None:
    restore_root_logging.setLevel(logging.WARNING)
    calls: list[dict] = []
    monkeypatch.setattr(flows, "document_training_flow", lambda **kw: calls.append(kw))
    monkeypatch.setattr("sys.argv", ["cs-train-documents", "--no-augment"])

    flows.documents_main()

    assert calls[0]["augment"] is False
    assert calls[0]["pretrained"] is True
    assert restore_root_logging.level == logging.INFO
    assert any(
        getattr(handler.formatter, "_fmt", None) == "%(levelname)s %(message)s"
        for handler in restore_root_logging.handlers
    )


@pytest.fixture
def document_tracking(
    mlflow_backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> str:
    monkeypatch.setattr(flows, "MLFLOW_TRACKING_URI", mlflow_backend)
    mlflow_experiment(DOCUMENT_EXPERIMENT_NAME, tmp_path / "artifacts")
    return mlflow_backend


def test_document_flow_records_the_run(tmp_path: Path, document_tracking: str) -> None:
    data = write_tiny_documents(tmp_path / "documents")
    output = tmp_path / "nn" / "scratch.pt"

    result = flows.document_training_flow(
        data_dir=data,
        output=output,
        report_dir=tmp_path / "reports",
        pretrained=False,
        augment=True,
        head_epochs=1,
        finetune_epochs=1,
        num_workers=0,
        track=True,
        device="cpu",
    )

    _, metadata = load_nn_bundle(output)
    assert metadata["kind"] == "document"
    assert metadata["run_id"] == result["run_id"]
    client = MlflowClient(tracking_uri=document_tracking)
    experiment = client.get_experiment_by_name(DOCUMENT_EXPERIMENT_NAME)
    (run,) = client.search_runs([experiment.experiment_id])
    assert run.info.run_name == "resnet18_scratch_aug"
    assert run.info.run_id == result["run_id"]
    assert "test_macro_f1" in run.data.metrics
    for metric in ("val_loss", "epoch_seconds"):
        steps = [p.step for p in client.get_metric_history(run.info.run_id, metric)]
        assert steps == [1, 2]
    artifacts = {item.path for item in client.list_artifacts(run.info.run_id)}
    assert {
        "scratch.pt",
        "resnet18_scratch_aug_learning_curves.png",
        "resnet18_scratch_aug_confusion_matrix.png",
    } <= artifacts


def test_tabular_parser_defaults_to_every_task() -> None:
    args = flows.build_tabular_parser().parse_args([])
    assert flows.selected_tasks(args.task) == TABULAR_TASKS
    assert args.epochs == TABULAR_MAX_EPOCHS
    assert args.track is True
    assert args.device is None


def test_tabular_parser_reads_one_task() -> None:
    args = flows.build_tabular_parser().parse_args(
        ["--task", "binary", "--epochs", "2", "--no-track", "--device", "cpu"]
    )
    assert flows.selected_tasks(args.task) == ("binary",)
    assert (args.epochs, args.track, args.device) == (2, False, "cpu")


@pytest.mark.parametrize("argv", [["--epochs", "0"], ["--task", "ranking"]])
def test_tabular_parser_rejects_bad_values(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        flows.build_tabular_parser().parse_args(argv)


def test_tabular_flow_loads_once_and_trains_each_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loads: list[Path] = []
    trained: list[tuple[str, int]] = []

    def load(path: Path) -> object:
        loads.append(path)
        return tabular_frame()

    def train(splits: object, **kwargs: object) -> MLPResult:
        trained.append((splits.task, kwargs["epochs"]))
        return MLPResult(splits.task, None, {"test_x": 1.0}, 1, 1, 10, [])

    monkeypatch.setattr(flows, "load_data", load)
    monkeypatch.setattr(flows, "train_mlp", train)
    results = flows.tabular_training_flow(
        data_path=tmp_path / "app.csv",
        tasks=("binary", "regression"),
        report_dir=tmp_path,
        epochs=2,
        track=False,
    )
    assert loads == [tmp_path / "app.csv"]
    assert trained == [("binary", 2), ("regression", 2)]
    assert set(results) == {"binary", "regression"}
    assert results["binary"]["metrics"] == {"test_x": 1.0}


def test_tabular_main_passes_the_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []
    monkeypatch.setattr(flows, "tabular_training_flow", lambda **kw: calls.append(kw))
    monkeypatch.setattr(
        "sys.argv", ["cs-train-mlp", "--task", "multiclass", "--no-track"]
    )
    flows.tabular_main()
    assert calls[0]["tasks"] == ("multiclass",)
    assert calls[0]["track"] is False


def test_tabular_flow_uses_the_configured_test_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sizes: list[float] = []
    real_make_splits = flows.make_splits

    def recording(task: str, frame: object, **kwargs: float) -> object:
        sizes.append(kwargs["test_size"])
        return real_make_splits(task, frame, **kwargs)

    monkeypatch.setattr(
        flows, "get_training_settings", lambda: TrainingSettings(test_size=0.3)
    )
    monkeypatch.setattr(flows, "load_data", lambda path: tabular_frame())
    monkeypatch.setattr(flows, "make_splits", recording)
    monkeypatch.setattr(
        flows,
        "train_mlp",
        lambda splits, **kw: MLPResult(splits.task, None, {}, 1, 1, 1, []),
    )
    flows.tabular_training_flow(
        data_path=tmp_path / "app.csv",
        tasks=("binary",),
        report_dir=tmp_path,
        track=False,
    )
    assert sizes == [0.3]
