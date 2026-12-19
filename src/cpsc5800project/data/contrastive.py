"""Two independent views of each unlabeled training image."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from cpsc5800project.data.image_classification import DatasetSplits
from cpsc5800project.models.resnet50 import IMAGENET_WEIGHTS


# Augmentation ablation. "default" is the main pipeline. The other names
# remove one step: both color jitter and blur, only blur, or only jitter.
AUGMENTATIONS = ("default", "crop-only", "no-blur", "no-jitter")


def training_augmentation(name: str = "default") -> transforms.Compose:
    """Create random 224-pixel views with ImageNet normalization."""
    if name not in AUGMENTATIONS:
        raise ValueError(f"Unknown augmentation {name!r}: {AUGMENTATIONS}.")
    preprocessing = IMAGENET_WEIGHTS.transforms()
    steps = [transforms.RandomResizedCrop(224)]
    if name in ("default", "no-blur"):
        steps.append(
            transforms.RandomApply(
                [transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8
            )
        )
    if name in ("default", "no-jitter"):
        steps.append(
            transforms.RandomApply(
                [transforms.GaussianBlur(23, sigma=(0.1, 2.0))], p=0.5
            )
        )
    steps += [
        transforms.ToTensor(),
        transforms.Normalize(preprocessing.mean, preprocessing.std),
    ]
    return transforms.Compose(steps)


@dataclass(frozen=True)
class TwoViewTransform:
    """Apply the same random pipeline twice to a single loaded image."""

    transform: Callable[[Image.Image], Tensor]

    def __call__(self, image: Image.Image) -> tuple[Tensor, Tensor]:
        return self.transform(image), self.transform(image)


def _collate_views(
    batch: list[tuple[Tensor, Tensor]],
) -> tuple[Tensor, Tensor]:
    """Stack first and second views separately, preserving image pairing."""
    first, second = zip(*batch)
    return torch.stack(first), torch.stack(second)


def build_adaptation_loader(
    splits: DatasetSplits,
    *,
    batch_size: int = 32,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = False,
    limit_images: int | None = None,
    augmentation: str = "default",
) -> DataLoader:
    """Shuffle training images and return paired views without labels.

    The optional image limit is for small development runs only. Keep
    partial batches so the training loop can skip only singletons.
    """
    if batch_size < 2:
        raise ValueError("SSCL requires a batch size of at least two.")
    if limit_images is not None and limit_images < 2:
        raise ValueError("SSCL requires at least two training images.")
    dataset = splits.adaptation(
        transform=TwoViewTransform(training_augmentation(augmentation))
    )
    if limit_images is not None:
        dataset = Subset(dataset, range(min(limit_images, len(dataset))))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        collate_fn=_collate_views,
    )
