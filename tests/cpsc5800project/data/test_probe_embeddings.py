"""Test the source-index join used by both downstream encoders."""

import pytest
import torch
from torch.utils.data import Dataset

from cpsc5800project.data.image_classification import (
    ImageClassificationDataset,
)
from cpsc5800project.data.probe_embeddings import load_paired_embeddings


def _view(indices):
    # The join uses metadata only; Dataset has no implemented image reader.
    return ImageClassificationDataset(
        Dataset(), indices, [0, 2, 1, 0, 1, 2], ["a", "b", "c"]
    )


def _payload(indices):
    features = torch.tensor(indices, dtype=torch.float32).reshape(-1, 1)
    features = features.expand(-1, 2048).clone()
    return {
        "baseline": features,
        "sscl": features + 100,
        "source_indices": torch.tensor(indices, dtype=torch.long),
    }


def test_aligns_both_encoders_and_targets_by_source_index(tmp_path):
    path = tmp_path / "train_embeddings.pt"
    torch.save(_payload([4, 1, 3]), path)

    features = load_paired_embeddings(path, _view([1, 3, 4]))
    labeled = features.select(_view([3, 1]))

    assert labeled.source_indices == (3, 1)
    assert labeled.targets.tolist() == [0, 2]
    assert labeled.baseline[:, 0].tolist() == [3, 1]
    assert labeled.sscl[:, 0].tolist() == [103, 101]
    assert labeled.baseline.shape == labeled.sscl.shape == (2, 2048)
    assert not labeled.baseline.requires_grad
    assert not labeled.sscl.requires_grad


@pytest.mark.parametrize("indices", [[1, 3], [1, 1, 4], [1, 3, 5]])
def test_rejects_partial_duplicate_and_foreign_indices(tmp_path, indices):
    path = tmp_path / "embeddings.pt"
    torch.save(_payload(indices), path)

    with pytest.raises(ValueError, match="complete partition"):
        load_paired_embeddings(path, _view([1, 3, 4]))


@pytest.mark.parametrize(
    "field, replacement, message",
    [
        ("source_indices", torch.ones(3), "long indices"),
        ("source_indices", torch.ones(3, 1, dtype=torch.long), "indices"),
        ("baseline", torch.zeros(3, 128), "2048"),
        ("sscl", torch.zeros(2, 2048), "2048"),
        ("sscl", torch.zeros(3, 2048, dtype=torch.long), "floating-point"),
        ("baseline", None, "must be tensors"),
    ],
)
def test_rejects_invalid_embedding_fields(
    tmp_path, field, replacement, message
):
    path = tmp_path / "embeddings.pt"
    payload = _payload([1, 3, 4])
    payload[field] = replacement
    torch.save(payload, path)

    with pytest.raises(ValueError, match=message):
        load_paired_embeddings(path, _view([1, 3, 4]))


def test_rejects_missing_embedding_field(tmp_path):
    path = tmp_path / "embeddings.pt"
    payload = _payload([1, 3, 4])
    del payload["sscl"]
    torch.save(payload, path)

    with pytest.raises(ValueError, match="Missing paired embedding fields"):
        load_paired_embeddings(path, _view([1, 3, 4]))


def test_rejects_labeled_view_outside_partition(tmp_path):
    path = tmp_path / "embeddings.pt"
    torch.save(_payload([1, 3, 4]), path)
    features = load_paired_embeddings(path, _view([1, 3, 4]))

    with pytest.raises(ValueError, match="No embedding for source index 5"):
        features.select(_view([5]))
