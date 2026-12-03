"""Build generated downstream inputs without reading any real images."""

import torch
from torch.utils.data import Dataset

from cpsc5800project.data.image_classification import (
    DatasetSplits,
    ImageClassificationDataset,
)
from cpsc5800project.data.splits import stratified_split_indices


def synthetic_splits(dataset, seed):
    # Feature-only test: any attempt to decode an image fails.
    class_count = 10 if dataset == "eurosat" else 9
    classes = [str(index) for index in range(class_count)]
    if dataset == "eurosat":
        labels = [label for label in range(class_count) for _ in range(125)]
        views = {
            name: ImageClassificationDataset(Dataset(), ids, labels, classes)
            for name, ids in stratified_split_indices(labels, seed).items()
        }
    else:
        views = {}
        for name, repeats in (("train", 100), ("val", 10), ("test", 12)):
            labels = list(range(class_count)) * repeats
            views[name] = ImageClassificationDataset(
                Dataset(), range(len(labels)), labels, classes
            )
    return DatasetSplits(**views, seed=seed)


def make_features(view):
    features = torch.zeros(len(view), 2048)
    features[torch.arange(len(view)), torch.tensor(view.targets)] = 4
    return {"baseline": features, "sscl": features.roll(7, dims=1)}


def write_embeddings(directory, name, view):
    # Reverse saved rows to ensure alignment is by source index, not row.
    features = make_features(view)
    torch.save(
        {
            **{key: value.flip(0) for key, value in features.items()},
            "source_indices": torch.tensor(view.indices).flip(0),
        },
        directory / f"{name}_embeddings.pt",
    )
