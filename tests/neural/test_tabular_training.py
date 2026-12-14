"""Task heads, losses and the MLP training run on a small synthetic frame."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import nn.tabular_training as tabular_training
from conftest import mlflow_experiment
from neural.test_tabular_data import tabular_frame
from nn.tabular_data import MULTICLASS_CLASSES, TABULAR_TASKS, make_splits
from nn.tabular_training import (
    HIDDEN_SIZES,
    TABULAR_EXPERIMENT_NAME,
    TargetCodec,
    build_loss,
    fit_tabular,
    train_mlp,
    validation_metric,
)
from nn.training import MACRO_F1, balanced_class_weights

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return tabular_frame()


def test_binary_loss_weights_the_positive_class() -> None:
    y = pd.Series([0, 0, 0, 1])
    codec = TargetCodec().fit("binary", y)
    loss = build_loss("binary", codec.encode(y), codec)
    assert isinstance(loss, torch.nn.BCEWithLogitsLoss)
    torch.testing.assert_close(loss.pos_weight, torch.tensor([3.0]))
    assert codec.output_dim == 1
    assert codec.encode(y).shape == (4, 1)


def test_multiclass_loss_is_balanced_cross_entropy() -> None:
    y = pd.Series(
        ["Working", "Working", "Pensioner", "State servant", "Commercial associate"]
    )
    codec = TargetCodec().fit("multiclass", y)
    encoded = codec.encode(y)
    loss = build_loss("multiclass", encoded, codec)
    assert isinstance(loss, torch.nn.CrossEntropyLoss)
    assert codec.classes == MULTICLASS_CLASSES
    assert codec.output_dim == 4
    expected = balanced_class_weights(encoded.numpy(), 4)
    torch.testing.assert_close(loss.weight, expected)


def test_multiclass_codec_rejects_an_unknown_label() -> None:
    codec = TargetCodec().fit("multiclass", pd.Series(["Working", "Pensioner"]))
    with pytest.raises(ValueError, match="Student"):
        codec.encode(pd.Series(["Student"]))


def test_regression_codec_round_trips() -> None:
    y = pd.Series([1000.0, 25000.0, 7000.0, 60000.0])
    codec = TargetCodec().fit("regression", y)
    encoded = codec.encode(y)
    assert encoded.shape == (4, 1)
    assert float(encoded.mean()) == pytest.approx(0.0, abs=1e-5)
    np.testing.assert_allclose(codec.decode(encoded), y.to_numpy(), rtol=1e-4)
    assert isinstance(build_loss("regression", encoded, codec), torch.nn.MSELoss)


def test_regression_decode_never_overflows() -> None:
    codec = TargetCodec().fit("regression", pd.Series([1000.0, 25000.0, 7000.0]))
    decoded = codec.decode(torch.full((2, 1), 1e6))
    assert np.isfinite(decoded).all()
    assert decoded.max() < 1e12


def test_binary_decode_is_a_probability() -> None:
    codec = TargetCodec().fit("binary", pd.Series([0, 1]))
    probabilities = codec.decode(torch.tensor([[-50.0], [0.0], [50.0]]))
    np.testing.assert_allclose(probabilities, [0.0, 0.5, 1.0], atol=1e-6)


def test_validation_metric_per_task() -> None:
    assert validation_metric("binary").name == "pr_auc"
    assert validation_metric("multiclass") is MACRO_F1
    assert validation_metric("regression").name == "r2_log"
    logits = torch.tensor([[2.0], [-2.0], [1.0], [-1.0]])
    targets = torch.tensor([[1.0], [0.0], [1.0], [0.0]])
    assert validation_metric("binary").score(logits, targets) == pytest.approx(1.0)
    assert validation_metric("regression").score(targets, targets) == pytest.approx(1.0)


EXPECTED_METRICS = {
    "binary": {"test_roc_auc", "test_pr_auc", "test_threshold", "test_recall"},
    "multiclass": {"test_accuracy", "test_macro_f1"},
    "regression": {"test_r2", "test_rmse", "test_mae"},
}


@pytest.mark.parametrize("task", TABULAR_TASKS)
def test_train_mlp_each_task(task: str, frame: pd.DataFrame, tmp_path: Path) -> None:
    result = train_mlp(
        make_splits(task, frame), report_dir=tmp_path, track=False, epochs=3, device=CPU
    )
    assert result.task == task
    assert result.run_id is None
    assert 1 <= result.epochs_run <= 3
    assert 1 <= result.best_epoch <= result.epochs_run
    assert result.n_parameters > 0
    assert EXPECTED_METRICS[task] <= set(result.metrics)
    assert all(np.isfinite(v) for v in result.metrics.values())
    assert (tmp_path / f"mlp_{task}_learning_curves.png").is_file()


def test_multiclass_writes_the_confusion_matrix(
    frame: pd.DataFrame, tmp_path: Path
) -> None:
    train_mlp(
        make_splits("multiclass", frame),
        report_dir=tmp_path,
        track=False,
        epochs=1,
        device=CPU,
    )
    assert (tmp_path / "mlp_multiclass_confusion_matrix.png").is_file()


def test_regression_writes_the_residual_plot(
    frame: pd.DataFrame, tmp_path: Path
) -> None:
    train_mlp(
        make_splits("regression", frame),
        report_dir=tmp_path,
        track=False,
        epochs=1,
        device=CPU,
    )
    assert (tmp_path / "mlp_regression_residuals.png").is_file()


def test_binary_threshold_comes_from_validation(
    frame: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    splits = make_splits("binary", frame)
    seen: list[np.ndarray] = []

    def recording(y_true: np.ndarray, y_proba: np.ndarray) -> tuple[float, float]:
        seen.append(np.asarray(y_true))
        return 0.5, 0.0

    monkeypatch.setattr(tabular_training, "choose_threshold", recording)
    result = train_mlp(splits, report_dir=tmp_path, track=False, epochs=1, device=CPU)
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], splits.y_val.to_numpy())
    assert result.metrics["test_threshold"] == 0.5


def test_train_mlp_logs_to_mlflow(
    frame: pd.DataFrame, tmp_path: Path, mlflow_backend: str
) -> None:
    import mlflow

    mlflow_experiment(TABULAR_EXPERIMENT_NAME, tmp_path / "artifacts")
    mlflow.set_experiment(TABULAR_EXPERIMENT_NAME)
    result = train_mlp(
        make_splits("binary", frame),
        report_dir=tmp_path / "reports",
        track=True,
        epochs=2,
        device=CPU,
    )
    run = mlflow.get_run(result.run_id)
    assert run.info.run_name == "mlp_binary"
    assert run.data.params["hidden_sizes"] == str(list(HIDDEN_SIZES))
    assert {"learning_rate", "rows_train", "loss", "n_parameters"} <= set(
        run.data.params
    )
    assert "test_pr_auc" in run.data.metrics
    history = mlflow.MlflowClient().get_metric_history(result.run_id, "val_pr_auc")
    assert len(history) == result.epochs_run


def test_odd_batch_does_not_crash(
    frame: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    splits = make_splits("binary", frame)
    monkeypatch.setattr(tabular_training, "BATCH_SIZE", len(splits.X_train) - 1)
    result = train_mlp(splits, report_dir=tmp_path, track=False, epochs=1, device=CPU)
    assert result.epochs_run == 1


def test_hidden_sizes_change_the_model(frame: pd.DataFrame, tmp_path: Path) -> None:
    splits = make_splits("binary", frame)
    small = train_mlp(
        splits,
        report_dir=tmp_path,
        track=False,
        epochs=1,
        device=CPU,
        hidden_sizes=(16,),
    )
    large = train_mlp(splits, report_dir=tmp_path, track=False, epochs=1, device=CPU)
    assert small.n_parameters < large.n_parameters


def test_run_name_override(frame: pd.DataFrame, tmp_path: Path) -> None:
    result = train_mlp(
        make_splits("binary", frame),
        report_dir=tmp_path,
        track=False,
        epochs=1,
        device=CPU,
        run_name="mlp_binary_small",
    )
    assert (tmp_path / "mlp_binary_small_learning_curves.png").is_file()
    assert result.task == "binary"


def test_batch_order_does_not_depend_on_model_size(
    frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    splits = make_splits("binary", frame)
    first_batches: list[torch.Tensor] = []
    real_fit = tabular_training.fit

    def spy(
        model: torch.nn.Module, train_loader: object, *args: object, **kwargs: object
    ) -> object:
        (numeric, _), _ = next(iter(train_loader))
        first_batches.append(numeric)
        return real_fit(model, train_loader, *args, **kwargs)

    monkeypatch.setattr(tabular_training, "fit", spy)
    for sizes in ((8,), (128, 64)):
        fit_tabular(
            "binary",
            splits.X_train,
            splits.y_train,
            splits.X_val,
            splits.y_val,
            features=splits.features,
            hidden_sizes=sizes,
            epochs=1,
            device=CPU,
        )
    assert torch.equal(first_batches[0], first_batches[1])


def test_one_lr_cut_fits_before_early_stopping(tmp_path: Path) -> None:
    from torch.optim.lr_scheduler import ReduceLROnPlateau

    from nn.training import EarlyStopping

    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0)
    scheduler = ReduceLROnPlateau(
        optimizer,
        factor=tabular_training.LR_FACTOR,
        patience=tabular_training.LR_PATIENCE,
    )
    stopper = EarlyStopping(tabular_training.PATIENCE, tmp_path / "best.pt")
    rates, stopped = [], False
    while not stopped:
        scheduler.step(1.0)
        stopped = stopper.step(1.0, model)
        rates.append(optimizer.param_groups[0]["lr"])
    assert len(rates) == tabular_training.PATIENCE + 1
    assert len(set(rates)) == 2
    assert rates.index(min(rates)) == tabular_training.LR_PATIENCE + 1
