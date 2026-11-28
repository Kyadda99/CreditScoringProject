"""Text training flow: tasks, MLflow record and the CLI."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient
from prefect.cache_policies import NO_CACHE
from prefect.testing.utilities import prefect_test_harness

from conftest import mlflow_experiment
from neural.test_text_training import synthetic_descriptions
from nn import flows
from nn.artifact import load_nn_bundle
from nn.text_training import TEXT_EXPERIMENT_NAME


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
