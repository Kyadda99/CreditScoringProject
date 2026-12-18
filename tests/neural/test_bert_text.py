"""DistilBERT fine-tuning on loan descriptions, with a tiny random model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

transformers = pytest.importorskip("transformers")

from nn.bert_text import (  # noqa: E402
    MAX_EPOCHS,
    BertTextClassifier,
    TokenizedTexts,
    _loader,
    build_parser,
    load_pretrained,
    train_bert,
)
from nn.text_training import label_classes  # noqa: E402

VOCAB = {
    "[PAD]": 0,
    "[UNK]": 1,
    "[CLS]": 2,
    "[SEP]": 3,
    "[MASK]": 4,
    "loan": 5,
    "car": 6,
    "card": 7,
    "credit": 8,
    "pay": 9,
}
MAX_LEN = 12
WORDS = {"car": "car loan pay", "credit_card": "credit card pay", "other": "loan"}


@pytest.fixture
def tokenizer() -> transformers.PreTrainedTokenizerBase:
    return transformers.DistilBertTokenizer(vocab=VOCAB)


def _model(num_labels: int) -> BertTextClassifier:
    torch.manual_seed(0)
    config = transformers.DistilBertConfig(
        vocab_size=len(VOCAB),
        dim=16,
        n_layers=1,
        n_heads=2,
        hidden_dim=32,
        max_position_embeddings=64,
        num_labels=num_labels,
    )
    return BertTextClassifier(transformers.DistilBertForSequenceClassification(config))


def _splits() -> dict[str, pd.DataFrame]:
    def frame(repeat: int) -> pd.DataFrame:
        labels = [
            name for name in ("other", "credit_card", "car") for _ in range(repeat)
        ]
        return pd.DataFrame({"text": [WORDS[name] for name in labels], "label": labels})

    return {"train": frame(10), "val": frame(3), "test": frame(3)}


def test_dataset_yields_ids_mask_and_label(
    tokenizer: transformers.PreTrainedTokenizerBase,
) -> None:
    long_text = " ".join(["loan"] * 200)
    dataset = TokenizedTexts(
        ["pay car", long_text], np.array([0, 1]), tokenizer, MAX_LEN
    )

    (ids, mask), label = dataset[1]

    assert ids.shape == (MAX_LEN,)
    assert int(mask.sum()) == MAX_LEN
    assert int(label) == 1
    assert int(dataset[0][0][1].sum()) == 4


def test_collate_trims_to_the_longest_text(
    tokenizer: transformers.PreTrainedTokenizerBase,
) -> None:
    dataset = TokenizedTexts(
        ["pay car", "pay car loan"], np.array([0, 1]), tokenizer, MAX_LEN
    )

    (ids, mask), labels = TokenizedTexts.collate([dataset[0], dataset[1]])

    assert ids.shape == (2, 5)
    assert mask.shape == (2, 5)
    assert labels.tolist() == [0, 1]


def test_trimmed_batch_gives_same_logits(
    tokenizer: transformers.PreTrainedTokenizerBase,
) -> None:
    model = _model(3).eval()
    dataset = TokenizedTexts(
        ["pay car", "credit card pay loan"], np.array([0, 1]), tokenizer, MAX_LEN
    )
    full_ids = torch.stack([dataset[i][0][0] for i in range(2)])
    full_mask = torch.stack([dataset[i][0][1] for i in range(2)])

    (ids, mask), _ = TokenizedTexts.collate([dataset[0], dataset[1]])

    with torch.no_grad():
        torch.testing.assert_close(
            model(ids, mask), model(full_ids, full_mask), atol=1e-5, rtol=1e-5
        )


def test_forward_returns_one_logit_per_class(
    tokenizer: transformers.PreTrainedTokenizerBase,
) -> None:
    model = _model(3)
    batch = tokenizer(["pay car"], return_tensors="pt")

    logits = model(batch["input_ids"], batch["attention_mask"])

    assert logits.shape == (1, 3)


def test_classes_follow_label_classes(
    tokenizer: transformers.PreTrainedTokenizerBase, tmp_path: Path
) -> None:
    splits = _splits()
    classes = label_classes(splits["train"])

    train_bert(
        splits,
        classes,
        _model(len(classes)),
        tokenizer,
        report_dir=tmp_path,
        track=False,
        output=None,
        epochs=1,
        device=torch.device("cpu"),
    )

    report = (tmp_path / "distilbert_classification_report.txt").read_text()
    positions = [report.index(name) for name in classes]
    assert positions == sorted(positions)
    assert classes == ["car", "credit_card", "other"]


def test_train_bert_returns_metrics_and_writes_reports(
    tokenizer: transformers.PreTrainedTokenizerBase, tmp_path: Path
) -> None:
    splits = _splits()
    classes = label_classes(splits["train"])

    result = train_bert(
        splits,
        classes,
        _model(len(classes)),
        tokenizer,
        report_dir=tmp_path,
        track=False,
        output=None,
        epochs=2,
        device=torch.device("cpu"),
    )

    assert set(result["metrics"]) == {
        "test_accuracy",
        "test_macro_f1",
        "test_loss",
        "best_epoch",
        "epochs_run",
        "best_val_loss",
        "train_seconds",
        "test_truncated_share",
    }
    assert 0.0 <= result["metrics"]["test_macro_f1"] <= 1.0
    assert result["epochs_run"] == len(result["history"])
    assert result["n_parameters"] > 0
    assert (tmp_path / "distilbert_learning_curves.png").is_file()
    assert (tmp_path / "distilbert_confusion_matrix.png").is_file()


def test_train_bert_saves_a_reloadable_model(
    tokenizer: transformers.PreTrainedTokenizerBase, tmp_path: Path
) -> None:
    splits = _splits()
    classes = label_classes(splits["train"])
    model = _model(len(classes))
    output = tmp_path / "out"

    train_bert(
        splits,
        classes,
        model,
        tokenizer,
        report_dir=tmp_path,
        track=False,
        output=output,
        epochs=1,
        device=torch.device("cpu"),
    )

    reloaded = transformers.AutoModelForSequenceClassification.from_pretrained(output)
    reloaded_tokenizer = transformers.AutoTokenizer.from_pretrained(output)
    batch = reloaded_tokenizer(
        ["pay car", "credit card"], return_tensors="pt", padding=True
    )
    model.eval()
    with torch.no_grad():
        expected = model(batch["input_ids"], batch["attention_mask"])
        actual = reloaded(**batch).logits
    torch.testing.assert_close(actual, expected)
    assert not torch.equal(
        reloaded.classifier.weight, _model(len(classes)).model.classifier.weight
    )
    assert reloaded.config.id2label[0] == "car"


def test_loader_indices_follow_the_given_class_order(
    tokenizer: transformers.PreTrainedTokenizerBase,
) -> None:
    frame = _splits()["val"]
    classes = ["other", "car", "credit_card"]

    labels = _loader(frame, classes, tokenizer, shuffle=False).dataset.labels

    assert labels.tolist() == [classes.index(name) for name in frame["label"]]


def test_dataset_counts_truncated_texts(
    tokenizer: transformers.PreTrainedTokenizerBase,
) -> None:
    texts = ["pay car", " ".join(["loan"] * 200), " ".join(["car"] * 10)]

    dataset = TokenizedTexts(texts, np.array([0, 1, 2]), tokenizer, MAX_LEN)

    assert dataset.truncated == 1


def test_load_pretrained_is_seeded_and_skips_hub_kernels(
    monkeypatch: pytest.MonkeyPatch,
    tokenizer: transformers.PreTrainedTokenizerBase,
) -> None:
    calls: list[dict[str, object]] = []

    def fake_model(*args: object, **kwargs: object) -> torch.nn.Module:
        calls.append(kwargs)
        return _model(int(kwargs["num_labels"])).model.__class__(
            transformers.DistilBertConfig(
                vocab_size=len(VOCAB),
                dim=16,
                n_layers=1,
                n_heads=2,
                hidden_dim=32,
                num_labels=int(kwargs["num_labels"]),
            )
        )

    monkeypatch.setattr(
        transformers.AutoModelForSequenceClassification, "from_pretrained", fake_model
    )
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer
    )

    torch.manual_seed(1)
    first, _ = load_pretrained(["a", "b", "c"])
    torch.manual_seed(2)
    second, _ = load_pretrained(["a", "b", "c"])

    for name, tensor in first.state_dict().items():
        torch.testing.assert_close(tensor, second.state_dict()[name])
    assert all(call["use_kernels"] is False for call in calls)


def test_cli_parser_defaults() -> None:
    args = build_parser().parse_args([])

    assert args.epochs == MAX_EPOCHS
    assert args.track is True
    assert args.save is True
