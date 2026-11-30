"""ResNet18 document classifier and its image transforms.

Serving imports this module to rebuild the network and preprocess uploads, so it
holds no training code.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import torch
from PIL import Image
from torch import nn
from torch.hub import load_state_dict_from_url
from torchvision.models import ResNet18_Weights
from torchvision.models.resnet import BasicBlock, ResNet
from torchvision.transforms import v2

from config import TORCH_CACHE_DIR

ARCH = "resnet18"
_FEATURES = 512

# The input size the ImageNet backbone was trained at.
IMAGE_SIZE = 224
# Short side of every page before the transforms. The download step stores
# pages at this size; 256 keeps the PNG tree near 1 GB instead of the 1000 px
# originals. Uploads are scaled the same way, so they reach the network like
# the pages it was scored on.
PREPROCESS_SIZE = 256
# ImageNet channel statistics, which the pretrained filters expect.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# Scanned pages sit a few degrees off square; more would tilt text lines.
ROTATION_DEGREES = 5.0
# Crops keep at least 80 % of the page, so the header and footer usually survive.
CROP_SCALE = (0.8, 1.0)
# Width/height of the crop: pages are about 0.75, kept within ~10 %.
CROP_RATIO = (0.70, 0.82)
# Scanner exposure and toner density vary between pages.
BRIGHTNESS = 0.2
CONTRAST = 0.2
# Corners uncovered by rotation are filled with white paper.
PAGE_FILL = 255


class DocumentResNet(ResNet):
    """torchvision ResNet18 whose frozen backbone stays fully frozen.

    `train()` would put every BatchNorm layer back into training mode, where
    its running statistics keep moving even though its weights are frozen.
    While `backbone_trainable` is False those layers stay in eval mode.
    """

    backbone_trainable: bool = True

    def train(self, mode: bool = True) -> DocumentResNet:
        """Set training mode, keeping a frozen backbone's BatchNorm in eval."""
        super().train(mode)
        if mode and not self.backbone_trainable:
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self


def _imagenet_state_dict() -> dict[str, torch.Tensor]:
    """ImageNet weights, downloaded once and cached under `TORCH_CACHE_DIR`."""
    return load_state_dict_from_url(
        ResNet18_Weights.IMAGENET1K_V1.url,
        model_dir=str(TORCH_CACHE_DIR / "hub" / "checkpoints"),
        progress=True,
        check_hash=True,
    )


def build_document_cnn(num_classes: int, pretrained: bool) -> DocumentResNet:
    """Build ResNet18 with a fresh `num_classes`-way head.

    Args:
        num_classes: Number of outputs of the final layer.
        pretrained: Start the backbone from ImageNet weights, which downloads
            them on first use; random initialisation otherwise.
    """
    model = DocumentResNet(BasicBlock, [2, 2, 2, 2])
    if pretrained:
        model.load_state_dict(_imagenet_state_dict())
    model.fc = nn.Linear(_FEATURES, num_classes)
    return model


def load_document_cnn(
    state_dict: dict[str, torch.Tensor], metadata: dict[str, Any]
) -> DocumentResNet:
    """Rebuild a trained classifier from a bundle, in eval mode.

    The backbone is never initialised from ImageNet, so nothing is downloaded;
    the bundle's weights replace every layer.

    Raises:
        ValueError: When the bundle is not a ResNet18 document classifier.
    """
    if metadata.get("kind") != "document" or metadata.get("arch") != ARCH:
        raise ValueError(
            f"not a {ARCH} document bundle: kind {metadata.get('kind')!r}, "
            f"arch {metadata.get('arch')!r}"
        )
    model = build_document_cnn(len(metadata["classes"]), pretrained=False)
    model.load_state_dict(state_dict)
    return model.eval()


def set_backbone_trainable(model: DocumentResNet, trainable: bool) -> None:
    """Freeze or unfreeze every layer except the `fc` head."""
    for name, parameter in model.named_parameters():
        parameter.requires_grad = trainable or name.startswith("fc.")
    model.backbone_trainable = trainable
    model.train(model.training)


def resize_short_side(image: Image.Image, size: int = PREPROCESS_SIZE) -> Image.Image:
    """Convert to grayscale and scale so the shorter side equals `size`.

    Grayscale comes first because Pillow resizes some modes coarsely. A page
    already at `size` comes back unchanged.
    """
    image = image.convert("L")
    width, height = image.size
    scale = size / min(width, height)
    target = (round(width * scale), round(height * scale))
    return image.resize(target, Image.Resampling.LANCZOS)


def _stored_page() -> partial[Image.Image]:
    """The download step's preprocessing; a partial, so workers can pickle it."""
    return partial(resize_short_side, size=PREPROCESS_SIZE)


def _tail() -> list[v2.Transform]:
    """Steps shared by every pipeline: three channels, float, ImageNet scale."""
    return [
        v2.Grayscale(num_output_channels=3),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]


def eval_transforms(image_size: int = IMAGE_SIZE) -> v2.Compose:
    """Deterministic preprocessing for validation, test and serving.

    Accepts an 8-bit PIL image in any mode, at any size: it first gets the
    download step's grayscale conversion and short-side resize, so a full-size
    upload reaches the network like the stored pages. The whole page is then
    resized to a square rather than cropped, because the header and footer
    carry the layout that tells the classes apart.

    Args:
        image_size: Side of the square input; serving passes the bundle's
            `image_size`.
    """
    return v2.Compose([_stored_page(), v2.Resize((image_size, image_size)), *_tail()])


def train_transforms(augment: bool) -> v2.Compose:
    """Training preprocessing; identical to `eval_transforms` without `augment`.

    Augmentation is limited to what a scanner does to a page. There is no
    flip: mirrored text never reaches the model in use.
    """
    if not augment:
        return eval_transforms()
    return v2.Compose(
        [
            _stored_page(),
            v2.RandomRotation(ROTATION_DEGREES, fill=PAGE_FILL),
            v2.RandomResizedCrop(IMAGE_SIZE, scale=CROP_SCALE, ratio=CROP_RATIO),
            v2.ColorJitter(brightness=BRIGHTNESS, contrast=CONTRAST),
            *_tail(),
        ]
    )
