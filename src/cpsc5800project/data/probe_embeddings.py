"""Align saved encoder features with the existing labeled dataset views."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from cpsc5800project.data.image_classification import (
    ImageClassificationDataset,
)
from cpsc5800project.models.resnet50 import ENCODER_DIM


@dataclass(frozen=True)
class LabeledEmbeddings:
    """Paired features and class targets in the same source-index order."""

    baseline: Tensor
    sscl: Tensor
    targets: Tensor
    source_indices: tuple[int, ...]


@dataclass(frozen=True)
class PairedEmbeddings:
    """Saved features for one complete partition, with no class targets."""

    baseline: Tensor
    sscl: Tensor
    source_indices: tuple[int, ...]

    def select(self, view: ImageClassificationDataset) -> LabeledEmbeddings:
        """Join a labeled view to both encoders by source image index."""
        row_by_source = {
            index: row for row, index in enumerate(self.source_indices)
        }
        try:
            rows = torch.tensor(
                [row_by_source[index] for index in view.indices],
                dtype=torch.long,
            )
        except KeyError as error:
            raise ValueError(
                f"No embedding for source index {error.args[0]}."
            ) from error

        return LabeledEmbeddings(
            self.baseline.index_select(0, rows),
            self.sscl.index_select(0, rows),
            torch.tensor(view.targets, dtype=torch.long),
            tuple(view.indices),
        )


def load_paired_embeddings(
    path: Path, partition: ImageClassificationDataset
) -> PairedEmbeddings:
    """Read a complete SSCL embedding file and verify partition membership.

    The join works even if rows have been reordered. Reject partial,
    duplicate, or foreign source indices rather than attaching wrong labels.
    Memory mapping avoids eagerly reading the full training feature matrix
    when only a labeled subset is needed.
    """
    payload = torch.load(
        path, map_location="cpu", weights_only=True, mmap=True
    )
    keys = {"baseline", "sscl", "source_indices"}
    if not isinstance(payload, dict) or not keys <= payload.keys():
        raise ValueError(f"Missing paired embedding fields in {path}.")
    baseline, sscl, indices = (
        payload["baseline"],
        payload["sscl"],
        payload["source_indices"],
    )
    if not all(
        isinstance(value, Tensor) for value in (baseline, sscl, indices)
    ):
        raise ValueError(f"Embedding fields must be tensors in {path}.")
    if indices.ndim != 1 or indices.dtype != torch.long:
        raise ValueError(f"Expected one-dimensional long indices in {path}.")
    expected_shape = (indices.numel(), ENCODER_DIM)
    for features in (baseline, sscl):
        if (
            features.shape != expected_shape
            or not features.is_floating_point()
        ):
            raise ValueError(
                f"Expected floating-point [N, {ENCODER_DIM}] features "
                f"in {path}."
            )
    source_indices = tuple(indices.tolist())
    if (
        len(source_indices) != len(partition)
        or len(set(source_indices)) != len(source_indices)
        or set(source_indices) != set(partition.indices)
    ):
        raise ValueError(
            f"Source indices in {path} do not match the complete partition."
        )
    return PairedEmbeddings(baseline, sscl, source_indices)
