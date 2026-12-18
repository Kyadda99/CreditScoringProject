"""Shared training loop: early stopping, fit, evaluate and the plots."""

from __future__ import annotations

import math
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
from torch import Tensor, nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset

from nn import training
from nn.training import (
    MACRO_F1,
    PERPLEXITY,
    EarlyStopping,
    EpochRecord,
    ValidationMetric,
    _row_weight,
    balanced_class_weights,
    classification_scores,
    evaluate,
    evaluate_with_predictions,
    fit,
    mlflow_epoch_logger,
    mlflow_run,
    plot_confusion_matrix,
    plot_history_overlay,
    plot_learning_curves,
    predict,
    validate,
    write_test_report,
)

CPU = torch.device("cpu")


def _fill(model: nn.Module, value: float) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(value)


def test_stops_exactly_patience_epochs_after_the_best(tmp_path: Path) -> None:
    model = nn.Linear(2, 2)
    stopper = EarlyStopping(patience=3, checkpoint_path=tmp_path / "best.pt")
    decisions = []
    for epoch, loss in enumerate([1.0, 0.5, 0.6, 0.7, 0.8], start=1):
        _fill(model, float(epoch))
        decisions.append(stopper.step(loss, model))
    assert decisions == [False, False, False, False, True]
    assert stopper.best_epoch == 2
    assert stopper.best_loss == 0.5


def test_restore_loads_the_best_epoch_weights(tmp_path: Path) -> None:
    model = nn.Linear(2, 2)
    stopper = EarlyStopping(patience=3, checkpoint_path=tmp_path / "best.pt")
    for epoch, loss in enumerate([1.0, 0.5, 0.6, 0.7, 0.8], start=1):
        _fill(model, float(epoch))
        stopper.step(loss, model)
    stopper.restore(model)
    for parameter in model.parameters():
        assert torch.equal(parameter, torch.full_like(parameter, 2.0))


def test_improvement_smaller_than_min_delta_does_not_count(tmp_path: Path) -> None:
    model = nn.Linear(2, 2)
    stopper = EarlyStopping(
        patience=1, checkpoint_path=tmp_path / "best.pt", min_delta=0.1
    )
    assert stopper.step(1.0, model) is False
    assert stopper.step(0.95, model) is True
    assert stopper.best_epoch == 1


def test_improvement_resets_the_counter(tmp_path: Path) -> None:
    model = nn.Linear(2, 2)
    stopper = EarlyStopping(patience=2, checkpoint_path=tmp_path / "best.pt")
    decisions = [stopper.step(loss, model) for loss in [1.0, 1.1, 0.9, 1.0, 1.0]]
    assert decisions == [False, False, False, False, True]
    assert stopper.best_epoch == 3


def test_an_explicit_epoch_number_is_reported_as_best(tmp_path: Path) -> None:
    stopper = EarlyStopping(patience=2, checkpoint_path=tmp_path / "best.pt")
    stopper.step(1.0, nn.Linear(2, 2), epoch=11)
    stopper.step(1.5, nn.Linear(2, 2), epoch=12)
    assert stopper.best_epoch == 11


def test_checkpoint_directory_is_created(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "best.pt"
    EarlyStopping(patience=1, checkpoint_path=path).step(1.0, nn.Linear(2, 2))
    assert path.is_file()


def test_restore_without_a_checkpoint_is_an_error(tmp_path: Path) -> None:
    stopper = EarlyStopping(patience=1, checkpoint_path=tmp_path / "best.pt")
    with pytest.raises(RuntimeError, match="no checkpoint"):
        stopper.restore(nn.Linear(2, 2))


def test_patience_must_be_positive(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="patience"):
        EarlyStopping(patience=0, checkpoint_path=tmp_path / "best.pt")


def _separable_loader(rows: int = 64, *, batch_size: int = 16) -> DataLoader:
    generator = torch.Generator().manual_seed(0)
    features = torch.randn(rows, 2, generator=generator)
    targets = (features[:, 0] > 0).long()
    return DataLoader(TensorDataset(features, targets), batch_size=batch_size)


def _flat_val_loader(rows: int = 32) -> DataLoader:
    # Zero inputs into a bias-free layer give zero logits whatever the weights,
    # so validation loss is exactly ln 2 every epoch.
    return DataLoader(
        TensorDataset(torch.zeros(rows, 2), torch.randint(0, 2, (rows,))),
        batch_size=8,
    )


def _fit_flat(
    tmp_path: Path, *, epochs: int, es_patience: int, lr_patience: int
) -> tuple[list[EpochRecord], list[EpochRecord]]:
    torch.manual_seed(0)
    model = nn.Linear(2, 2, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    seen: list[EpochRecord] = []
    history = fit(
        model,
        _separable_loader(),
        _flat_val_loader(),
        epochs=epochs,
        optimizer=optimizer,
        scheduler=ReduceLROnPlateau(optimizer, factor=0.5, patience=lr_patience),
        early_stopping=EarlyStopping(
            patience=es_patience, checkpoint_path=tmp_path / "best.pt"
        ),
        loss_fn=nn.CrossEntropyLoss(),
        device=CPU,
        clip_norm=10.0,
        on_epoch=seen.append,
    )
    return history, seen


def test_halts_early_when_validation_loss_is_flat(tmp_path: Path) -> None:
    history, _ = _fit_flat(tmp_path, epochs=20, es_patience=3, lr_patience=0)
    assert len(history) == 4
    assert [record.epoch for record in history] == [1, 2, 3, 4]


def test_runs_every_epoch_without_a_stop(tmp_path: Path) -> None:
    history, _ = _fit_flat(tmp_path, epochs=3, es_patience=10, lr_patience=0)
    assert len(history) == 3


def test_learning_rate_drops_after_the_plateau(tmp_path: Path) -> None:
    history, _ = _fit_flat(tmp_path, epochs=20, es_patience=3, lr_patience=0)
    assert [record.lr for record in history] == pytest.approx([0.1, 0.1, 0.05, 0.025])


def test_on_epoch_sees_every_record(tmp_path: Path) -> None:
    history, seen = _fit_flat(tmp_path, epochs=20, es_patience=3, lr_patience=0)
    assert seen == history


def test_records_carry_losses_and_macro_f1(tmp_path: Path) -> None:
    history, _ = _fit_flat(tmp_path, epochs=2, es_patience=5, lr_patience=5)
    for record in history:
        assert record.train_loss > 0
        assert record.val_loss == pytest.approx(torch.log(torch.tensor(2.0)))
        assert 0.0 <= record.val_metric <= 1.0


def test_learns_a_separable_task_and_restores_the_best_epoch(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = nn.Linear(2, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    stopper = EarlyStopping(patience=2, checkpoint_path=tmp_path / "best.pt")
    history = fit(
        model,
        _separable_loader(),
        _separable_loader(),
        epochs=15,
        optimizer=optimizer,
        scheduler=ReduceLROnPlateau(optimizer),
        early_stopping=stopper,
        loss_fn=nn.CrossEntropyLoss(),
        device=CPU,
        clip_norm=1.0,
    )
    best = min(history, key=lambda record: record.val_loss)
    assert stopper.best_epoch == best.epoch
    assert evaluate(model, _separable_loader(), CPU)["loss"] == pytest.approx(
        best.val_loss, rel=1e-5
    )
    assert history[-1].val_metric > 0.9


def test_gradient_norm_is_clipped(tmp_path: Path) -> None:
    model = nn.Linear(2, 2)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    huge = DataLoader(
        TensorDataset(torch.full((4, 2), 1e6), torch.tensor([0, 1, 0, 1])),
        batch_size=4,
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    fit(
        model,
        huge,
        huge,
        epochs=1,
        optimizer=optimizer,
        scheduler=ReduceLROnPlateau(optimizer),
        early_stopping=EarlyStopping(patience=1, checkpoint_path=tmp_path / "best.pt"),
        loss_fn=nn.CrossEntropyLoss(),
        device=CPU,
        clip_norm=0.01,
    )
    step = torch.cat(
        [
            (after.detach() - start).flatten()
            for after, start in zip(model.parameters(), before, strict=True)
        ]
    )
    # Plain SGD with lr 1 moves the weights by exactly the clipped gradient.
    assert step.norm().item() <= 0.01 * (1 + 1e-4)
    assert step.norm().item() > 0


def test_epoch_numbers_continue_from_first_epoch(tmp_path: Path) -> None:
    """A second training stage continues the epoch count instead of restarting."""
    torch.manual_seed(0)
    model = nn.Linear(2, 2, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    stopper = EarlyStopping(patience=10, checkpoint_path=tmp_path / "best.pt")
    history = fit(
        model,
        _separable_loader(),
        _flat_val_loader(),
        epochs=3,
        optimizer=optimizer,
        scheduler=ReduceLROnPlateau(optimizer),
        early_stopping=stopper,
        loss_fn=nn.CrossEntropyLoss(),
        device=CPU,
        clip_norm=1.0,
        first_epoch=6,
    )
    assert [record.epoch for record in history] == [6, 7, 8]
    # Flat validation loss: the first epoch of the stage stays the best.
    assert stopper.best_epoch == 6


def test_epochs_must_be_positive(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="epochs"):
        _fit_flat(tmp_path, epochs=0, es_patience=1, lr_patience=0)


class _TwoInputs(nn.Module):
    """Returns logits from `(features, shift)`, as the text model takes a pair."""

    def __init__(self) -> None:
        """One linear layer."""
        super().__init__()
        self.linear = nn.Linear(2, 2)

    def forward(self, features: Tensor, shift: Tensor) -> Tensor:
        """Linear logits plus a per-row shift."""
        return self.linear(features) + shift.unsqueeze(1)


def _pair_loader() -> DataLoader:
    features = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    shift = torch.zeros(4)
    targets = torch.tensor([0, 1, 0, 1])

    def collate(
        rows: list[tuple[Tensor, Tensor, Tensor]],
    ) -> tuple[tuple[Tensor, Tensor], Tensor]:
        features, shifts, labels = zip(*rows, strict=True)
        return (torch.stack(features), torch.stack(shifts)), torch.stack(labels)

    return DataLoader(
        list(zip(features, shift, targets, strict=True)),
        batch_size=3,
        collate_fn=collate,
    )


def _identity_classifier() -> _TwoInputs:
    model = _TwoInputs()
    with torch.no_grad():
        model.linear.weight.copy_(torch.eye(2) * 10)
        model.linear.bias.zero_()
    return model


def test_tuple_inputs_are_unpacked_into_the_model() -> None:
    metrics = evaluate(_identity_classifier(), _pair_loader(), CPU)
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert set(metrics) == {"accuracy", "macro_f1", "loss"}


def _uneven_loader(*, batch_size: int = 3) -> DataLoader:
    """Five rows whose losses all differ, split into uneven batches."""
    features = torch.tensor(
        [[2.0, 0.0], [0.0, 1.0], [1.0, 0.5], [0.3, 2.0], [0.5, 0.1]]
    )
    targets = torch.tensor([0, 1, 1, 0, 1])
    return DataLoader(TensorDataset(features, targets), batch_size=batch_size)


def _weighted_ce() -> nn.CrossEntropyLoss:
    return nn.CrossEntropyLoss(weight=torch.tensor([1.0, 5.0]))


def _fixed_linear() -> nn.Linear:
    model = nn.Linear(2, 2)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, -0.5], [-0.3, 0.8]]))
        model.bias.copy_(torch.tensor([0.1, -0.2]))
    return model


def _batch_mean_of_means(model: nn.Module, loss_fn: nn.Module) -> float:
    total, rows = 0.0, 0
    with torch.no_grad():
        for features, targets in _uneven_loader():
            total += loss_fn(model(features), targets).item() * len(targets)
            rows += len(targets)
    return total / rows


def test_weighted_loss_is_exact_over_all_rows_not_per_batch() -> None:
    model = _fixed_linear()
    loss_fn = _weighted_ce()
    features, targets = next(iter(_uneven_loader(batch_size=5)))
    with torch.no_grad():
        exact = loss_fn(model(features), targets).item()
    reported = evaluate(model, _uneven_loader(), CPU, loss_fn=loss_fn)["loss"]
    assert reported == pytest.approx(exact)
    assert reported != pytest.approx(_batch_mean_of_means(model, loss_fn))


def test_train_loss_is_the_exact_weighted_mean(tmp_path: Path) -> None:
    """A zero learning rate keeps the weights fixed for the whole epoch.

    The training loss must then equal the exact loss over the training rows.
    """
    model = _fixed_linear()
    loss_fn = _weighted_ce()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    history = fit(
        model,
        _uneven_loader(),
        _uneven_loader(),
        epochs=1,
        optimizer=optimizer,
        scheduler=ReduceLROnPlateau(optimizer),
        early_stopping=EarlyStopping(patience=1, checkpoint_path=tmp_path / "b.pt"),
        loss_fn=loss_fn,
        device=CPU,
        clip_norm=1.0,
    )
    exact = evaluate(model, _uneven_loader(), CPU, loss_fn=loss_fn)["loss"]
    assert history[0].train_loss == pytest.approx(exact)
    assert history[0].train_loss == pytest.approx(history[0].val_loss)
    assert history[0].train_loss != pytest.approx(_batch_mean_of_means(model, loss_fn))


def test_custom_loss_function_is_used() -> None:
    class _Seven(nn.Module):
        def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
            return logits.sum() * 0 + 7.0

    metrics = evaluate(_identity_classifier(), _pair_loader(), CPU, loss_fn=_Seven())
    assert metrics["loss"] == 7.0


def test_evaluation_leaves_the_model_in_eval_mode_without_gradients() -> None:
    model = _identity_classifier()
    evaluate(model, _pair_loader(), CPU)
    assert model.training is False
    assert all(parameter.grad is None for parameter in model.parameters())


def test_evaluate_with_predictions_runs_one_pass() -> None:
    metrics, y_true, y_pred = evaluate_with_predictions(
        _identity_classifier(), _pair_loader(), CPU
    )
    assert metrics == evaluate(_identity_classifier(), _pair_loader(), CPU)
    assert y_true.tolist() == [0, 1, 0, 1]
    assert y_pred.tolist() == [0, 1, 0, 1]


def test_classification_scores_with_and_without_a_prefix() -> None:
    assert classification_scores([0, 1, 1, 0], [0, 1, 0, 0]) == pytest.approx(
        {"accuracy": 0.75, "macro_f1": (0.8 + 2 / 3) / 2}
    )
    assert set(classification_scores([0], [0], prefix="test")) == {
        "test_accuracy",
        "test_macro_f1",
    }


def test_predict_returns_targets_and_predictions_in_order() -> None:
    y_true, y_pred = predict(_identity_classifier(), _pair_loader(), CPU)
    assert y_true.tolist() == [0, 1, 0, 1]
    assert y_pred.tolist() == [0, 1, 0, 1]


def _is_png(path: Path) -> bool:
    return path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_plot_learning_curves_writes_a_png(tmp_path: Path) -> None:
    history = [
        EpochRecord(epoch=1, train_loss=1.0, val_loss=0.9, val_metric=0.3, lr=1e-3),
        EpochRecord(epoch=2, train_loss=0.7, val_loss=0.8, val_metric=0.4, lr=1e-3),
        EpochRecord(epoch=3, train_loss=0.5, val_loss=0.85, val_metric=0.4, lr=5e-4),
    ]
    path = tmp_path / "plots" / "curves.png"
    plot_learning_curves(history, path)
    assert _is_png(path)


def test_plot_learning_curves_marks_a_given_best_epoch(tmp_path: Path) -> None:
    history = [
        EpochRecord(epoch=1, train_loss=1.0, val_loss=0.9, val_metric=0.3, lr=1e-3),
        EpochRecord(epoch=2, train_loss=0.7, val_loss=0.8, val_metric=0.4, lr=1e-3),
    ]
    plot_learning_curves(history, tmp_path / "curves.png", best_epoch=1)
    assert _is_png(tmp_path / "curves.png")
    with pytest.raises(ValueError, match="best_epoch 5"):
        plot_learning_curves(history, tmp_path / "other.png", best_epoch=5)


def test_plot_learning_curves_rejects_an_empty_history(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty"):
        plot_learning_curves([], tmp_path / "curves.png")


def test_plot_confusion_matrix_writes_a_png(tmp_path: Path) -> None:
    path = tmp_path / "confusion.png"
    plot_confusion_matrix([0, 1, 1, 2], [0, 1, 2, 2], ["a", "b", "c"], path)
    assert _is_png(path)


def test_write_test_report_writes_plot_and_per_class_report(tmp_path: Path) -> None:
    write_test_report(
        [0, 1, 1, 2], [0, 1, 2, 2], ["a", "b", "c"], tmp_path, "model", track=False
    )
    assert _is_png(tmp_path / "model_confusion_matrix.png")
    report = (tmp_path / "model_classification_report.txt").read_text(encoding="utf-8")
    assert "macro avg" in report
    assert all(name in report for name in ["a", "b", "c"])


def test_mlflow_helpers_do_nothing_without_tracking() -> None:
    with mlflow_run(False, "unused") as run_id:
        assert run_id is None
    assert mlflow_epoch_logger(False) is None


def test_balanced_weights_upweight_the_rare_class() -> None:
    weights = balanced_class_weights(np.array([0, 0, 0, 1]), num_classes=2)
    torch.testing.assert_close(weights, torch.tensor([4 / 6, 4 / 2]))


def _neg_mse(logits: Tensor, targets: Tensor) -> float:
    return -float(((logits - targets) ** 2).mean())


def _regression_loader(rows: int = 32) -> DataLoader:
    generator = torch.Generator().manual_seed(1)
    features = torch.randn(rows, 2, generator=generator)
    targets = features.sum(dim=1, keepdim=True)
    return DataLoader(TensorDataset(features, targets), batch_size=8)


def test_fit_uses_the_given_metric(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    seen: list[float] = []

    def score(logits: Tensor, targets: Tensor) -> float:
        value = _neg_mse(logits, targets)
        seen.append(value)
        return value

    history = fit(
        model,
        _regression_loader(),
        _regression_loader(),
        epochs=3,
        optimizer=optimizer,
        scheduler=ReduceLROnPlateau(optimizer),
        early_stopping=EarlyStopping(patience=5, checkpoint_path=tmp_path / "b.pt"),
        loss_fn=nn.MSELoss(),
        device=CPU,
        clip_norm=1.0,
        metric=ValidationMetric("neg_mse", score),
    )
    assert [record.metric_name for record in history] == ["neg_mse"] * 3
    assert [record.val_metric for record in history] == pytest.approx(seen)
    for record in history:
        assert record.val_metric == pytest.approx(-record.val_loss, rel=1e-5)


def test_fit_defaults_to_macro_f1(tmp_path: Path) -> None:
    history, _ = _fit_flat(tmp_path, epochs=1, es_patience=5, lr_patience=5)
    assert history[0].metric_name == "macro_f1"
    assert MACRO_F1.name == "macro_f1"


def test_epoch_logger_keys_by_metric_name() -> None:
    log = mlflow_epoch_logger(True)
    assert log is not None
    with mock.patch("mlflow.log_metrics") as log_metrics:
        log(EpochRecord(1, 1.0, 0.9, 0.2, 1e-3, metric_name="pr_auc"))
        log(EpochRecord(2, 1.0, 0.9, 0.3, 1e-3))
    first, second = (call.args[0] for call in log_metrics.call_args_list)
    assert first["val_pr_auc"] == 0.2
    assert "val_macro_f1" not in first
    assert second["val_macro_f1"] == 0.3


def test_learning_curve_panel_titled_by_metric(tmp_path: Path) -> None:
    history = [
        EpochRecord(1, 1.0, 0.9, 0.2, 1e-3, metric_name="pr_auc"),
        EpochRecord(2, 0.8, 0.85, 0.25, 1e-3, metric_name="pr_auc"),
    ]
    import matplotlib.pyplot as plt

    titles: list[str] = []
    real_savefig = plt.Figure.savefig

    def capture(fig: plt.Figure, *args: object, **kwargs: object) -> None:
        titles.extend(ax.get_title() for ax in fig.axes)
        real_savefig(fig, *args, **kwargs)

    with mock.patch.object(plt.Figure, "savefig", capture):
        plot_learning_curves(history, tmp_path / "curves.png")
    assert _is_png(tmp_path / "curves.png")
    assert "Validation pr_auc" in titles


def _history(metric: str = "macro_f1", epochs: int = 3) -> list[EpochRecord]:
    return [
        EpochRecord(
            epoch=e,
            train_loss=1.0 / e,
            val_loss=0.9 / e,
            val_metric=0.1 * e,
            lr=1e-3,
            metric_name=metric,
        )
        for e in range(1, epochs + 1)
    ]


def test_overlay_writes_a_png_for_two_histories(tmp_path: Path) -> None:
    path = tmp_path / "plots" / "overlay.png"
    returned = plot_history_overlay(
        {"small": _history(epochs=2), "large": _history(epochs=3)},
        path,
        best_epochs={"small": 2, "large": 1},
    )
    assert returned == path
    assert _is_png(path)


def test_overlay_rejects_an_empty_mapping_or_history(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no histories"):
        plot_history_overlay({}, tmp_path / "a.png")
    with pytest.raises(ValueError, match="empty"):
        plot_history_overlay({"small": []}, tmp_path / "b.png")


def test_overlay_rejects_histories_with_different_metrics(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="metric"):
        plot_history_overlay(
            {"a": _history("pr_auc"), "b": _history("macro_f1")}, tmp_path / "c.png"
        )


def test_overlay_rejects_a_best_epoch_outside_its_history(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="best epoch 7"):
        plot_history_overlay(
            {"a": _history()}, tmp_path / "d.png", best_epochs={"a": 7}
        )


class _TinyLM(nn.Module):
    """Returns `(batch, vocab, length)` logits, like the sequence wrappers."""

    VOCAB = 7

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.embed = nn.Embedding(self.VOCAB, self.VOCAB)

    def forward(self, ids: Tensor) -> Tensor:
        return self.embed(ids).transpose(1, 2)


def _sequence_rows() -> list[tuple[Tensor, Tensor]]:
    lengths = [2, 5, 3, 4, 1, 5]
    rows = []
    for row, length in enumerate(lengths):
        ids = torch.full((5,), 0, dtype=torch.long)
        ids[:length] = torch.arange(length) % _TinyLM.VOCAB + 1
        targets = torch.full((5,), -100, dtype=torch.long)
        targets[:length] = (torch.arange(length) + row) % _TinyLM.VOCAB
        rows.append((ids, targets))
    return rows


def _sequence_loader(batch_size: int) -> DataLoader:
    rows = _sequence_rows()
    dataset = TensorDataset(
        torch.stack([ids for ids, _ in rows]), torch.stack([t for _, t in rows])
    )
    return DataLoader(dataset, batch_size=batch_size)


def test_row_weight_counts_only_non_ignored_targets() -> None:
    targets = torch.tensor([[1, 2, -100], [3, -100, -100]])
    assert _row_weight(nn.CrossEntropyLoss(), targets) == 3.0
    weight = torch.tensor([1.0, 2.0, 5.0])
    weighted = nn.CrossEntropyLoss(weight=weight)
    assert _row_weight(weighted, torch.tensor([0, 1, 1, 2])) == 10.0


def test_streaming_validation_does_not_depend_on_batch_size() -> None:
    model, loss_fn = _TinyLM(), nn.CrossEntropyLoss()
    one = validate(model, _sequence_loader(1), CPU, loss_fn=loss_fn, metric=PERPLEXITY)
    four = validate(model, _sequence_loader(4), CPU, loss_fn=loss_fn, metric=PERPLEXITY)
    ids, targets = next(iter(_sequence_loader(6)))
    with torch.no_grad():
        whole = float(loss_fn(model(ids), targets))
    assert one["loss"] == pytest.approx(four["loss"], rel=1e-6)
    assert one["loss"] == pytest.approx(whole, rel=1e-6)


def test_streaming_validation_reports_exp_of_the_loss() -> None:
    result = validate(
        _TinyLM(),
        _sequence_loader(4),
        CPU,
        loss_fn=nn.CrossEntropyLoss(),
        metric=PERPLEXITY,
    )
    assert result["perplexity"] == pytest.approx(math.exp(result["loss"]))


def test_streaming_validation_does_not_keep_logits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("logits must not be collected")

    monkeypatch.setattr(training, "_collect", refuse)
    result = validate(
        _TinyLM(),
        _sequence_loader(2),
        CPU,
        loss_fn=nn.CrossEntropyLoss(),
        metric=PERPLEXITY,
    )
    assert set(result) == {"loss", "perplexity"}


def test_validation_metric_needs_exactly_one_scorer() -> None:
    with pytest.raises(ValueError):
        ValidationMetric("neither")
    with pytest.raises(ValueError):
        ValidationMetric("both", score=lambda logits, targets: 0.0, from_loss=math.exp)


def test_fit_logs_val_perplexity(tmp_path: Path) -> None:
    model = _TinyLM()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    history = fit(
        model,
        _sequence_loader(2),
        _sequence_loader(3),
        epochs=2,
        optimizer=optimizer,
        scheduler=ReduceLROnPlateau(optimizer),
        early_stopping=EarlyStopping(patience=5, checkpoint_path=tmp_path / "b.pt"),
        loss_fn=nn.CrossEntropyLoss(),
        device=CPU,
        clip_norm=1.0,
        metric=PERPLEXITY,
    )
    assert len(history) == 2
    for record in history:
        assert record.metric_name == "perplexity"
        assert record.val_metric == pytest.approx(math.exp(record.val_loss))
