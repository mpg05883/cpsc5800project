"""Extract paired, frozen ResNet-50 representations for downstream probes."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from cpsc5800project.models.resnet50 import ENCODER_DIM


@dataclass(frozen=True)
class FrozenEmbeddings:
    """Raw encoder features in the same image order for both encoders."""

    baseline: Tensor
    sscl: Tensor


def extract_frozen_embeddings(
    baseline_encoder: nn.Module,
    sscl_encoder: nn.Module,
    loader: DataLoader,
    *,
    device: str | torch.device = "cpu",
) -> FrozenEmbeddings:
    """Extract 2,048-dimensional features, never projection-head outputs.

    The loader must use deterministic ImageNet V2 preprocessing and
    yield (images, labels) in a fixed order. Labels are ignored.
    Both encoders remain frozen with fixed BatchNorm statistics.
    """
    baseline_encoder.to(device).requires_grad_(False).eval()
    sscl_encoder.to(device).requires_grad_(False).eval()
    baseline_batches = []
    sscl_batches = []

    with torch.inference_mode():
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            baseline = baseline_encoder(images)
            sscl = sscl_encoder(images)
            expected_shape = (images.size(0), ENCODER_DIM)
            if baseline.shape != expected_shape or (
                sscl.shape != expected_shape
            ):
                raise ValueError(
                    "Both encoders must return [N, 2048] features."
                )
            baseline_batches.append(baseline.cpu())
            sscl_batches.append(sscl.cpu())

    # Allocate ordinary tensors outside inference mode so a trainable
    # classification probe can save these inputs for its backward pass.
    with torch.inference_mode(False):
        if not baseline_batches:
            return FrozenEmbeddings(
                torch.empty(0, ENCODER_DIM), torch.empty(0, ENCODER_DIM)
            )
        return FrozenEmbeddings(
            torch.cat(baseline_batches), torch.cat(sscl_batches)
        )
