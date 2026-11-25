"""Self-supervised contrastive learning with two views per image."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from itertools import chain

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader


def nt_xent_loss(projections: Tensor, temperature: float = 0.2) -> Tensor:
    """Compute symmetric NT-Xent for [all first views, all second views]."""
    if (
        projections.ndim != 2
        or projections.size(0) < 4
        or projections.size(0) % 2 != 0
    ):
        raise ValueError("Expected a [2N, D] matrix with N >= 2.")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive.")

    z = F.normalize(projections, p=2, dim=1)
    logits = (z @ z.T) / temperature
    logits.fill_diagonal_(float("-inf"))
    count = z.size(0)
    targets = (torch.arange(count, device=z.device) + count // 2) % count
    return F.cross_entropy(logits, targets)


@dataclass(frozen=True)
class EpochMetrics:
    """Mean contrastive loss and processed image and batch counts."""

    epoch: int
    loss: float
    images: int
    batches: int


def fine_tune_sscl(
    encoder: nn.Module,
    projection_head: nn.Module,
    loader: DataLoader,
    *,
    device: str | torch.device = "cpu",
    epochs: int = 20,
    learning_rate: float = 1e-4,
    temperature: float = 0.2,
    on_epoch: Callable[[EpochMetrics], None] | None = None,
) -> list[EpochMetrics]:
    """Update both the SSCL encoder and projection head without labels."""
    if epochs < 1:
        raise ValueError("Epochs must be positive.")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive.")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive.")

    encoder.to(device).requires_grad_(True).train()
    projection_head.to(device).requires_grad_(True).train()
    optimizer = torch.optim.AdamW(
        chain(encoder.parameters(), projection_head.parameters()),
        lr=learning_rate,
    )

    history = []
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        images_seen = 0
        batches_seen = 0
        for view_1, view_2 in loader:
            if view_1.shape != view_2.shape:
                raise ValueError("The two view batches must match in shape.")
            count = view_1.size(0)
            if count < 2:
                continue

            images = torch.cat(
                (
                    view_1.to(device, non_blocking=True),
                    view_2.to(device, non_blocking=True),
                ),
                dim=0,
            )
            optimizer.zero_grad(set_to_none=True)
            projections = projection_head(encoder(images))
            loss = nt_xent_loss(projections, temperature)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite SSCL loss.")
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * count
            images_seen += count
            batches_seen += 1

        if images_seen == 0:
            raise ValueError("No training batches have at least two images.")
        metrics = EpochMetrics(
            epoch=epoch,
            loss=total_loss / images_seen,
            images=images_seen,
            batches=batches_seen,
        )
        history.append(metrics)
        if on_epoch is not None:
            on_epoch(metrics)
    return history
