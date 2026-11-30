"""Tests for the document CNN and its image transforms."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import torchvision
from PIL import Image, ImageDraw
from torch import nn
from torchvision.transforms import v2

from config import TORCH_CACHE_DIR
from nn import image_model
from nn.artifact import load_nn_bundle, save_nn_bundle
from nn.image_model import (
    ARCH,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PREPROCESS_SIZE,
    build_document_cnn,
    eval_transforms,
    load_document_cnn,
    set_backbone_trainable,
    train_transforms,
)


def _batchnorms(model: nn.Module) -> list[nn.BatchNorm2d]:
    return [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]


def test_output_has_one_logit_per_class() -> None:
    model = build_document_cnn(16, pretrained=False)

    assert model(torch.zeros(2, 3, 224, 224)).shape == (2, 16)


def test_state_dict_keys_match_torchvision_resnet18() -> None:
    ours = build_document_cnn(16, pretrained=False).state_dict()
    reference = torchvision.models.resnet18().state_dict()

    def backbone(keys: object) -> set[str]:
        return {key for key in keys if not key.startswith("fc.")}

    assert backbone(ours) == backbone(reference)
    assert ours["fc.weight"].shape == (16, 512)


def test_frozen_backbone_leaves_only_fc_trainable() -> None:
    model = build_document_cnn(16, pretrained=False)

    set_backbone_trainable(model, False)
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"fc.weight", "fc.bias"}

    set_backbone_trainable(model, True)
    assert all(p.requires_grad for p in model.parameters())


def test_frozen_batchnorm_stays_in_eval_and_keeps_running_stats() -> None:
    model = build_document_cnn(16, pretrained=False)
    set_backbone_trainable(model, False)
    before = model.bn1.running_mean.clone()

    model.train()
    model(torch.randn(4, 3, 224, 224))

    assert all(not bn.training for bn in _batchnorms(model))
    assert model.fc.training
    assert torch.equal(model.bn1.running_mean, before)


def test_unfrozen_batchnorm_trains() -> None:
    model = build_document_cnn(16, pretrained=False)
    set_backbone_trainable(model, False)

    set_backbone_trainable(model, True)
    model.train()

    assert all(bn.training for bn in _batchnorms(model))


def test_freezing_keeps_eval_mode() -> None:
    model = build_document_cnn(16, pretrained=False).eval()

    set_backbone_trainable(model, False)

    assert not model.training
    assert not model.fc.training


def test_pretrained_loads_imagenet_weights_without_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference = torchvision.models.resnet18().state_dict()
    calls: list[None] = []

    def fake_state_dict() -> dict[str, torch.Tensor]:
        calls.append(None)
        return reference

    monkeypatch.setattr(image_model, "_imagenet_state_dict", fake_state_dict)

    model = build_document_cnn(16, pretrained=True)

    assert len(calls) == 1
    assert torch.equal(model.conv1.weight, reference["conv1.weight"])
    assert model.fc.out_features == 16


@pytest.fixture
def page() -> Image.Image:
    image = Image.new("L", (256, 340), 255)
    draw = ImageDraw.Draw(image)
    draw.rectangle((20, 20, 230, 50), fill=0)
    draw.rectangle((20, 100, 120, 300), fill=60)
    return image


def test_eval_output_is_a_normalised_three_channel_square(page: Image.Image) -> None:
    tensor = eval_transforms()(page)

    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == torch.float32
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    pixels = tensor * std + mean
    assert torch.allclose(pixels[0], pixels[1], atol=1e-5)
    assert torch.allclose(pixels[1], pixels[2], atol=1e-5)
    white = [(1.0 - m) / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD, strict=True)]
    assert tensor[:, -1, -1].tolist() == pytest.approx(white, abs=1e-5)


def test_eval_is_deterministic(page: Image.Image) -> None:
    transform = eval_transforms()

    assert torch.equal(transform(page), transform(page))


def test_train_without_augment_equals_eval(page: Image.Image) -> None:
    assert torch.equal(train_transforms(False)(page), eval_transforms()(page))


def test_augment_depends_on_the_seed(page: Image.Image) -> None:
    transform = train_transforms(True)

    torch.manual_seed(0)
    first = transform(page)
    torch.manual_seed(1)
    second = transform(page)
    torch.manual_seed(0)
    again = transform(page)

    assert first.shape == (3, 224, 224)
    assert not torch.equal(first, second)
    assert torch.equal(first, again)


def test_augment_never_flips() -> None:
    flips = (v2.RandomHorizontalFlip, v2.RandomVerticalFlip)

    assert not any(isinstance(t, flips) for t in train_transforms(True).transforms)


@pytest.mark.parametrize("mode", ["1", "P", "RGB", "RGBA"])
def test_transforms_match_the_grayscale_training_input_for_any_mode(
    page: Image.Image, mode: str
) -> None:
    upload = page.resize((1000, 1300)).convert(mode)
    as_trained = upload.convert("L")

    assert torch.equal(eval_transforms()(upload), eval_transforms()(as_trained))
    augment = train_transforms(True)
    torch.manual_seed(0)
    first = augment(upload)
    torch.manual_seed(0)
    assert torch.equal(first, augment(as_trained))


def test_imagenet_weights_are_cached_on_the_data_drive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict]] = []

    def fake_download(url: str, **kwargs: object) -> dict[str, torch.Tensor]:
        calls.append((url, kwargs))
        return {}

    monkeypatch.setattr(image_model, "load_state_dict_from_url", fake_download)

    image_model._imagenet_state_dict()

    ((url, kwargs),) = calls
    assert url == torchvision.models.ResNet18_Weights.IMAGENET1K_V1.url
    assert kwargs["model_dir"] == str(TORCH_CACHE_DIR / "hub" / "checkpoints")
    assert kwargs["check_hash"] is True


def test_full_size_upload_is_preprocessed_like_the_stored_pages(
    page: Image.Image,
) -> None:
    upload = page.resize((1000, 1300))
    # What the download step stored: grayscale, short side 256 with LANCZOS.
    stored = upload.convert("L").resize(
        (PREPROCESS_SIZE, round(1300 * PREPROCESS_SIZE / 1000)),
        Image.Resampling.LANCZOS,
    )

    assert torch.equal(eval_transforms()(upload), eval_transforms()(stored))
    augment = train_transforms(True)
    torch.manual_seed(0)
    first = augment(upload)
    torch.manual_seed(0)
    assert torch.equal(first, augment(stored))


def test_eval_transforms_take_the_bundle_image_size(page: Image.Image) -> None:
    assert eval_transforms(160)(page).shape == (3, 160, 160)


def _bundle(
    tmp_path: Path, kind: str = "document", arch: str = ARCH
) -> tuple[nn.Module, dict[str, torch.Tensor], dict[str, Any]]:
    model = build_document_cnn(16, pretrained=False)
    with torch.no_grad():
        model.fc.bias.add_(1.0)
    path = tmp_path / "document_cnn.pt"
    metadata = {"kind": kind, "arch": arch, "classes": [str(i) for i in range(16)]}
    save_nn_bundle(path, model, metadata)
    state, loaded = load_nn_bundle(path)
    return model, state, loaded


def test_load_document_cnn_rebuilds_the_trained_model_without_downloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_download() -> None:
        raise AssertionError("serving must not download weights")

    monkeypatch.setattr(image_model, "_imagenet_state_dict", no_download)
    trained, state, metadata = _bundle(tmp_path)

    model = load_document_cnn(state, metadata)

    assert not model.training
    batch = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert torch.equal(model(batch), trained.eval()(batch))


@pytest.mark.parametrize(("kind", "arch"), [("text", ARCH), ("document", "vgg16")])
def test_load_document_cnn_rejects_other_bundles(
    tmp_path: Path, kind: str, arch: str
) -> None:
    _, state, metadata = _bundle(tmp_path, kind=kind, arch=arch)

    with pytest.raises(ValueError, match="document"):
        load_document_cnn(state, metadata)
