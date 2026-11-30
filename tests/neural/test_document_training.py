"""Tests for the document dataset and the CNN training run (CPU, no downloads)."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image

from config import DOCUMENT_MODEL_PATH
from nn import document_training, training
from nn.artifact import load_nn_bundle
from nn.document_training import (
    FINETUNE_LR,
    HEAD_LR,
    SCRATCH_LR,
    DocumentImages,
    default_output,
    make_loaders,
    run_name,
    train_document_cnn,
)
from nn.documents_data import CLASS_TO_INDEX, DOCUMENT_CLASSES
from nn.image_model import (
    DocumentResNet,
    build_document_cnn,
    eval_transforms,
    set_backbone_trainable,
    train_transforms,
)

SPLITS = ("train", "val", "test")


def write_tiny_documents(root: Path, per_split: int = 2) -> Path:
    """Write `per_split` 32x40 grayscale pages per class into every split."""
    for split in SPLITS:
        for index, name in enumerate(DOCUMENT_CLASSES):
            folder = root / split / name
            folder.mkdir(parents=True)
            for i in range(per_split):
                shade = (index * 15 + i * 3) % 256
                Image.new("L", (32, 40), shade).save(folder / f"{i}.png")
    return root


@pytest.fixture
def documents(tmp_path: Path) -> Path:
    return write_tiny_documents(tmp_path / "documents")


def test_dataset_uses_class_to_index_not_alphabetical_order(documents: Path) -> None:
    dataset = DocumentImages(documents / "train", eval_transforms())
    targets = {path.parent.name: target for path, target in dataset.samples}

    assert len(dataset) == 2 * len(DOCUMENT_CLASSES)
    assert targets["invoice"] == CLASS_TO_INDEX["invoice"] == 11
    assert targets == CLASS_TO_INDEX
    image, target = dataset[0]
    assert image.shape == (3, 224, 224)
    assert target == dataset.samples[0][1]


def test_dataset_rejects_a_missing_class_folder(documents: Path) -> None:
    for page in (documents / "train" / "memo").iterdir():
        page.unlink()
    (documents / "train" / "memo").rmdir()

    with pytest.raises(ValueError, match="memo"):
        DocumentImages(documents / "train", eval_transforms())


def test_dataset_rejects_an_unknown_class_folder(documents: Path) -> None:
    (documents / "train" / "receipt").mkdir()

    with pytest.raises(ValueError, match="receipt"):
        DocumentImages(documents / "train", eval_transforms())


def test_dataset_survives_pickle(documents: Path) -> None:
    dataset = DocumentImages(documents / "train", train_transforms(True))
    copy = pickle.loads(pickle.dumps(dataset))

    torch.manual_seed(0)
    original = dataset[0][0]
    torch.manual_seed(0)
    restored = copy[0][0]

    assert torch.equal(original, restored)


def test_val_and_test_loaders_never_augment(documents: Path) -> None:
    loaders = make_loaders(documents, augment=True, num_workers=0)

    for split in ("val", "test"):
        dataset = loaders[split].dataset
        path, _ = dataset.samples[0]
        expected = eval_transforms()(Image.open(path).convert("L"))
        assert torch.equal(dataset[0][0], expected)


def test_run_names_cover_every_variant() -> None:
    assert run_name(True, True) == "resnet18_pretrained_aug"
    assert run_name(True, False) == "resnet18_pretrained_noaug"
    assert run_name(False, True) == "resnet18_scratch_aug"
    assert run_name(False, False) == "resnet18_scratch_noaug"


def test_only_the_shipped_variant_writes_document_cnn() -> None:
    assert default_output(True, True) == DOCUMENT_MODEL_PATH
    others = {
        default_output(p, a) for p, a in ((True, False), (False, True), (False, False))
    }
    assert len(others) == 3
    assert DOCUMENT_MODEL_PATH not in others


@pytest.fixture
def backbone_calls(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    calls: list[bool] = []

    def spy(model: DocumentResNet, trainable: bool) -> None:
        calls.append(trainable)
        set_backbone_trainable(model, trainable)

    monkeypatch.setattr(document_training, "set_backbone_trainable", spy)
    return calls


def _train(documents: Path, tmp_path: Path, pretrained: bool) -> dict[str, Any]:
    return train_document_cnn(
        documents,
        pretrained=pretrained,
        augment=True,
        output=tmp_path / "model.pt",
        report_dir=tmp_path / "reports",
        track=False,
        head_epochs=1,
        finetune_epochs=1,
        num_workers=0,
        device=torch.device("cpu"),
    )


def test_pretrained_run_trains_head_then_whole_network(
    documents: Path,
    tmp_path: Path,
    backbone_calls: list[bool],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        document_training,
        "build_document_cnn",
        lambda num_classes, pretrained: build_document_cnn(
            num_classes, pretrained=False
        ),
    )

    result = _train(documents, tmp_path, pretrained=True)

    assert backbone_calls == [False, True]
    assert [record.epoch for record in result["history"]] == [1, 2]
    assert [record.lr for record in result["history"]] == [HEAD_LR, FINETUNE_LR]
    assert len(result["epoch_seconds"]) == 2
    assert result["run_id"] is None

    state, metadata = load_nn_bundle(tmp_path / "model.pt")
    build_document_cnn(len(DOCUMENT_CLASSES), pretrained=False).load_state_dict(state)
    assert metadata["kind"] == "document"
    assert metadata["classes"] == list(DOCUMENT_CLASSES)
    assert metadata["image_size"] == 224
    assert metadata["arch"] == "resnet18"
    assert metadata["pretrained"] is True
    assert metadata["augment"] is True
    assert metadata["run_id"] is None
    assert metadata["params"]["head_lr"] == HEAD_LR
    assert metadata["params"]["pretrained"] is True
    assert {"test_accuracy", "test_macro_f1", "mean_epoch_seconds"} <= set(
        metadata["metrics"]
    )


def test_head_stage_optimises_only_the_head_and_the_best_stage_is_shipped(
    documents: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models: list[DocumentResNet] = []

    def build(num_classes: int, pretrained: bool) -> DocumentResNet:
        models.append(build_document_cnn(num_classes, pretrained=False))
        return models[-1]

    optimised: list[set[str]] = []
    real_adam = document_training._adam

    def adam(parameters: list[torch.nn.Parameter], lr: float) -> torch.optim.Adam:
        ids = {id(p) for p in parameters}
        names = {n for n, p in models[0].named_parameters() if id(p) in ids}
        optimised.append(names)
        return real_adam(parameters, lr)

    # Stage 1 scores best; stage 2 is worse, so its weights must not ship.
    losses = iter([1.0, 2.0])
    snapshots: list[torch.Tensor] = []

    def scripted_evaluate(
        model: DocumentResNet, *args: object, **kwargs: object
    ) -> dict[str, float]:
        snapshots.append(model.fc.weight.detach().clone())
        return {"loss": next(losses), "macro_f1": 0.0, "accuracy": 0.0}

    monkeypatch.setattr(document_training, "build_document_cnn", build)
    monkeypatch.setattr(document_training, "_adam", adam)
    monkeypatch.setattr(training, "evaluate", scripted_evaluate)

    result = _train(documents, tmp_path, pretrained=True)

    assert optimised[0] == {"fc.weight", "fc.bias"}
    assert len(optimised[1]) == len(list(models[0].parameters()))
    assert result["best_epoch"] == 1
    assert not torch.equal(snapshots[0], snapshots[1])
    state, _ = load_nn_bundle(tmp_path / "model.pt")
    assert torch.equal(state["fc.weight"], snapshots[0])


@pytest.mark.parametrize("augment", [True, False])
def test_augment_flag_reaches_only_the_train_loader(
    documents: Path, augment: bool
) -> None:
    train = make_loaders(documents, augment=augment, num_workers=0)["train"].dataset
    # A mid-grey page: jitter cannot change an all-black one.
    index = 16
    path, _ = train.samples[index]
    expected = eval_transforms()(Image.open(path).convert("L"))

    draws = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        draws.append(train[index][0])

    assert torch.equal(draws[0], draws[1]) is not augment
    assert torch.equal(draws[0], expected) is not augment


@pytest.mark.parametrize(
    ("head_epochs", "finetune_epochs", "name"),
    [(0, 1, "head_epochs"), (1, 0, "finetune_epochs")],
)
def test_non_positive_epochs_fail_before_training(
    documents: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    head_epochs: int,
    finetune_epochs: int,
    name: str,
) -> None:
    def no_loaders(*args: object, **kwargs: object) -> None:
        raise AssertionError("validation must come before any work")

    monkeypatch.setattr(document_training, "make_loaders", no_loaders)

    with pytest.raises(ValueError, match=name):
        train_document_cnn(
            documents,
            pretrained=True,
            augment=True,
            output=tmp_path / "model.pt",
            report_dir=tmp_path / "reports",
            track=False,
            head_epochs=head_epochs,
            finetune_epochs=finetune_epochs,
            num_workers=0,
            device=torch.device("cpu"),
        )


def test_scratch_run_is_one_stage_with_the_same_budget_and_named_reports(
    documents: Path, tmp_path: Path, backbone_calls: list[bool]
) -> None:
    result = _train(documents, tmp_path, pretrained=False)

    assert False not in backbone_calls
    assert result["epochs_run"] == 2
    assert [record.lr for record in result["history"]] == [SCRATCH_LR, SCRATCH_LR]

    names = {path.name for path in (tmp_path / "reports").iterdir()}
    assert {
        "resnet18_scratch_aug_learning_curves.png",
        "resnet18_scratch_aug_confusion_matrix.png",
        "resnet18_scratch_aug_classification_report.txt",
    } <= names
