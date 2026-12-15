"""LSTM and baseline training on a tiny synthetic corpus."""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
import pytest
import torch

import nn.text_training as text_training
from nn.artifact import load_nn_bundle
from nn.baseline import build_tfidf_baseline
from nn.text_model import TextLSTMClassifier
from nn.text_training import (
    MAX_LEN,
    LSTMConfig,
    baseline_params,
    label_classes,
    run_baseline,
    train_lstm,
)
from nn.tokenizer import Vocabulary

CPU = torch.device("cpu")

Trained = tuple[dict, Path, Path]

KEYWORDS = {"car": "vehicle", "credit_card": "card", "wedding": "ceremony"}
FILLER = ["please", "loan", "need", "money", "thanks", "pay", "my", "the", "for"]


def synthetic_descriptions(per_class: int = 40, seed: int = 0) -> pd.DataFrame:
    """Unique texts whose label is given away by one keyword."""
    rng = random.Random(seed)
    rows = []
    for label, keyword in KEYWORDS.items():
        for index in range(per_class):
            words = rng.sample(FILLER, 4) + [keyword, f"w{index}"]
            rng.shuffle(words)
            rows.append({"text": " ".join(words), "label": label})
    return pd.DataFrame(rows)


def _splits() -> dict[str, pd.DataFrame]:
    frame = synthetic_descriptions()
    shuffled = frame.sample(frac=1.0, random_state=0).reset_index(drop=True)
    return {
        "train": shuffled.iloc[:84].reset_index(drop=True),
        "val": shuffled.iloc[84:102].reset_index(drop=True),
        "test": shuffled.iloc[102:].reset_index(drop=True),
    }


def test_classes_are_the_sorted_training_labels() -> None:
    train = pd.DataFrame({"label": ["wedding", "car", "car", "credit_card"]})
    assert label_classes(train) == ["car", "credit_card", "wedding"]


def test_baseline_scores_val_and_test(tmp_path: Path) -> None:
    splits = _splits()
    result = run_baseline(
        splits, label_classes(splits["train"]), report_dir=tmp_path, track=False
    )
    assert result["run_id"] is None
    assert set(result["metrics"]) == {
        "val_accuracy",
        "val_macro_f1",
        "test_accuracy",
        "test_macro_f1",
    }
    assert result["metrics"]["test_macro_f1"] > 0.9
    assert (tmp_path / "tfidf_logreg_confusion_matrix.png").is_file()


def test_baseline_logs_the_parameters_of_the_pipeline_it_fitted() -> None:
    pipeline = build_tfidf_baseline()
    params = baseline_params(pipeline)
    assert params["tfidf__ngram_range"] == str(
        pipeline.get_params()["tfidf__ngram_range"]
    )
    assert params["tfidf__sublinear_tf"] is True
    assert params["model__class_weight"] == "balanced"
    assert "tfidf__tokenizer" not in params


def test_baseline_rejects_a_test_label_unseen_in_training(tmp_path: Path) -> None:
    splits = _splits()
    splits["test"].loc[0, "label"] = "vacation"
    with pytest.raises(ValueError, match="vacation"):
        run_baseline(
            splits, label_classes(splits["train"]), report_dir=tmp_path, track=False
        )


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Trained:
    root = tmp_path_factory.mktemp("lstm")
    splits = _splits()
    output = root / "text_lstm.pt"
    result = train_lstm(
        splits,
        label_classes(splits["train"]),
        output=output,
        report_dir=root / "reports",
        track=False,
        epochs=3,
        device=CPU,
    )
    return result, output, root / "reports"


def test_lstm_result_reports_the_restored_epoch(trained: Trained) -> None:
    result, _, _ = trained
    assert result["run_id"] is None
    assert 1 <= result["best_epoch"] <= result["epochs_run"] <= 3
    assert result["metrics"]["best_epoch"] == result["best_epoch"]
    assert {"test_accuracy", "test_macro_f1", "test_loss"} <= set(result["metrics"])


def test_bundle_is_written_before_any_plot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plotting failure must not cost the trained model."""

    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("plotting failed")

    monkeypatch.setattr(text_training, "plot_learning_curves", broken)
    splits = _splits()
    output = tmp_path / "text_lstm.pt"
    with pytest.raises(RuntimeError, match="plotting failed"):
        train_lstm(
            splits,
            label_classes(splits["train"]),
            output=output,
            report_dir=tmp_path,
            track=False,
            epochs=1,
            device=CPU,
        )
    assert load_nn_bundle(output)[1]["kind"] == "text"


def test_lstm_writes_curves_and_confusion_matrix(trained: Trained) -> None:
    _, _, reports = trained
    assert (reports / "lstm_learning_curves.png").is_file()
    assert (reports / "lstm_confusion_matrix.png").is_file()
    assert (reports / "lstm_classification_report.txt").is_file()


def test_lstm_bundle_rebuilds_the_model(trained: Trained) -> None:
    result, output, _ = trained
    state_dict, metadata = load_nn_bundle(output)
    assert metadata["kind"] == "text"
    assert metadata["classes"] == ["car", "credit_card", "wedding"]
    assert metadata["max_len"] == MAX_LEN
    assert metadata["best_epoch"] == result["best_epoch"]
    vocab = Vocabulary.from_dict(metadata["vocab"])
    assert metadata["hyperparameters"]["vocab_size"] == len(vocab)
    model = TextLSTMClassifier(**metadata["hyperparameters"])
    model.load_state_dict(state_dict)


def test_lstm_vocabulary_comes_from_training_texts_only(trained: Trained) -> None:
    _, output, _ = trained
    _, metadata = load_nn_bundle(output)
    vocab = Vocabulary.from_dict(metadata["vocab"])
    training_words = {
        word for text in _splits()["train"]["text"] for word in text.split()
    }
    assert set(metadata["vocab"]["tokens"]) <= training_words
    assert len(vocab) > 2


def test_no_bundle_when_output_is_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("a bundle was written")

    monkeypatch.setattr(text_training, "save_nn_bundle", refuse)
    splits = _splits()
    result = train_lstm(
        splits,
        label_classes(splits["train"]),
        output=None,
        report_dir=tmp_path / "reports",
        track=False,
        epochs=1,
        device=CPU,
    )
    assert not list(tmp_path.rglob("*.pt"))
    assert len(result["history"]) == result["epochs_run"] == 1
    best = next(r for r in result["history"] if r.epoch == result["best_epoch"])
    assert result["best_val_macro_f1"] == best.val_metric
    assert result["n_parameters"] > 0


def test_config_reaches_the_model_and_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged: dict = {}
    built: list[TextLSTMClassifier] = []
    original = text_training.TextLSTMClassifier

    def spy(**kwargs: object) -> TextLSTMClassifier:
        built.append(original(**kwargs))
        return built[-1]

    monkeypatch.setattr(text_training, "TextLSTMClassifier", spy)
    monkeypatch.setattr(text_training.mlflow, "log_params", logged.update)
    monkeypatch.setattr(text_training.mlflow, "log_metrics", lambda *a, **k: None)
    monkeypatch.setattr(text_training.mlflow, "log_artifact", lambda *a, **k: None)
    monkeypatch.setattr(text_training, "mlflow_epoch_logger", lambda track: None)
    monkeypatch.setattr(text_training, "write_test_report", lambda *a, **k: None)

    class _Run:
        def __enter__(self) -> str:
            return "run"

        def __exit__(self, *exc: object) -> None:
            return None

    monkeypatch.setattr(text_training, "mlflow_run", lambda track, name: _Run())
    config = LSTMConfig(hidden_dim=16, num_layers=2, dropout=0.1, learning_rate=5e-4)
    splits = _splits()
    train_lstm(
        splits,
        label_classes(splits["train"]),
        output=None,
        report_dir=tmp_path,
        track=True,
        epochs=1,
        device=CPU,
        config=config,
    )
    assert built[0].lstm.hidden_size == 16
    assert built[0].lstm.num_layers == 2
    assert (logged["hidden_dim"], logged["num_layers"]) == (16, 2)
    assert (logged["dropout"], logged["learning_rate"]) == (0.1, 5e-4)


def test_on_epoch_exception_stops_before_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def never(*args: object, **kwargs: object) -> None:
        raise AssertionError("test texts were scored")

    def stop(record: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(text_training, "evaluate_with_predictions", never)
    splits = _splits()
    with pytest.raises(KeyboardInterrupt):
        train_lstm(
            splits,
            label_classes(splits["train"]),
            output=None,
            report_dir=tmp_path,
            track=False,
            epochs=2,
            device=CPU,
            on_epoch=stop,
        )


def test_a_one_layer_bundle_keeps_the_old_hyperparameter_keys(tmp_path: Path) -> None:
    splits = _splits()
    output = tmp_path / "text_lstm.pt"
    train_lstm(
        splits,
        label_classes(splits["train"]),
        output=output,
        report_dir=tmp_path / "reports",
        track=False,
        epochs=1,
        device=CPU,
    )
    assert "num_layers" not in load_nn_bundle(output)[1]["hyperparameters"]


def test_a_two_layer_bundle_records_its_depth(tmp_path: Path) -> None:
    splits = _splits()
    output = tmp_path / "text_lstm.pt"
    train_lstm(
        splits,
        label_classes(splits["train"]),
        output=output,
        report_dir=tmp_path / "reports",
        track=False,
        epochs=1,
        device=CPU,
        config=LSTMConfig(num_layers=2),
    )
    assert load_nn_bundle(output)[1]["hyperparameters"]["num_layers"] == 2
