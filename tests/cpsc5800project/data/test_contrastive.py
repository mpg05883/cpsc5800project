"""Verify unlabeled paired views and their preprocessing."""

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.models import ResNet50_Weights

from cpsc5800project.data import contrastive
from cpsc5800project.data.image_classification import (
    DatasetSplits,
    ImageClassificationDataset,
)


class CountingImages(Dataset):
    def __init__(self):
        self.reads = []

    def __len__(self):
        return 7

    def __getitem__(self, index):
        self.reads.append(index)
        return Image.new("RGB", (64, 64), (index, 20, 30)), index % 2


@pytest.fixture
def image_splits():
    source = CountingImages()

    def partition(indices):
        return ImageClassificationDataset(
            source, indices, [i % 2 for i in range(7)], ("a", "b")
        )

    splits = DatasetSplits(
        train=partition([0, 2, 3, 5, 6]),
        val=partition([1]),
        test=partition([4]),
    )
    return source, splits


def test_two_views_load_each_training_image_once(image_splits, monkeypatch):
    source, splits = image_splits
    calls = []

    def augment(image):
        calls.append(image)
        return torch.full((3, 224, 224), float(len(calls)))

    monkeypatch.setattr(
        contrastive, "training_augmentation", lambda name: augment
    )
    loader = contrastive.build_adaptation_loader(splits, batch_size=5)
    first, second = next(iter(loader))
    assert sorted(source.reads) == splits.train.indices
    assert len(calls) == 10
    assert all(calls[i] is calls[i + 1] for i in range(0, 10, 2))
    assert first.shape == second.shape == (5, 3, 224, 224)
    torch.testing.assert_close(
        first[:, 0, 0, 0], torch.arange(1, 10, 2).float()
    )
    torch.testing.assert_close(
        second[:, 0, 0, 0], torch.arange(2, 11, 2).float()
    )
    assert not hasattr(loader.dataset, "targets")


def test_augmentation_produces_independent_normalized_rgb_views():
    pipeline = contrastive.training_augmentation()
    crop, color, blur, tensor, normalize = pipeline.transforms
    assert isinstance(crop, transforms.RandomResizedCrop)
    assert crop.size == (224, 224)
    assert isinstance(color.transforms[0], transforms.ColorJitter)
    assert isinstance(blur.transforms[0], transforms.GaussianBlur)
    assert isinstance(tensor, transforms.ToTensor)
    preprocessing = ResNet50_Weights.IMAGENET1K_V2.transforms()
    assert normalize.mean == preprocessing.mean
    assert normalize.std == preprocessing.std

    torch.manual_seed(42)
    image = Image.fromarray(
        np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
    )
    first, second = contrastive.TwoViewTransform(pipeline)(image)
    assert first.shape == second.shape == (3, 224, 224)
    assert first.dtype == second.dtype == torch.float32
    assert torch.isfinite(first).all() and torch.isfinite(second).all()
    assert not torch.equal(first, second)


def test_development_limit_and_partial_batches(image_splits):
    _, splits = image_splits
    loader = contrastive.build_adaptation_loader(
        splits, batch_size=2, limit_images=3
    )
    batches = list(loader)
    assert len(loader.dataset) == 3
    assert [first.shape[0] for first, _ in batches] == [2, 1]


def test_rejects_batch_size_without_negatives(image_splits):
    _, splits = image_splits
    with pytest.raises(ValueError, match="batch size"):
        contrastive.build_adaptation_loader(splits, batch_size=1)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("default", [transforms.ColorJitter, transforms.GaussianBlur]),
        ("no-blur", [transforms.ColorJitter]),
        ("no-jitter", [transforms.GaussianBlur]),
        ("crop-only", []),
    ],
)
def test_augmentation_ablations_remove_one_step_at_a_time(name, expected):
    steps = contrastive.training_augmentation(name).transforms
    assert isinstance(steps[0], transforms.RandomResizedCrop)
    assert isinstance(steps[-2], transforms.ToTensor)
    assert isinstance(steps[-1], transforms.Normalize)
    applied = [type(step.transforms[0]) for step in steps[1:-2]]
    assert applied == expected


def test_unknown_augmentation_is_rejected():
    with pytest.raises(ValueError, match="Unknown augmentation"):
        contrastive.training_augmentation("flip")
