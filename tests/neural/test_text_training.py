"""LSTM and baseline training on a tiny synthetic corpus."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import nn.text_training as text_training
from nn.artifact import load_nn_bundle
from nn.baseline import build_tfidf_baseline
from nn.text_model import TextLSTMClassifier
from nn.text_training import (
    MAX_LEN,
    balanced_class_weights,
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


def test_balanced_weights_upweight_the_rare_class() -> None:
    weights = balanced_class_weights(np.array([0, 0, 0, 1]), num_classes=2)
    torch.testing.assert_close(weights, torch.tensor([4 / 6, 4 / 2]))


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
