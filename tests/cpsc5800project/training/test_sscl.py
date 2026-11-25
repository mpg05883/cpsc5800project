"""Test NT-Xent and optimization with small differentiable models."""

import math
from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from cpsc5800project.training.sscl import fine_tune_sscl, nt_xent_loss


@pytest.mark.parametrize("count", [2, 3, 32])
def test_identical_views_have_log_number_of_nonself_views_loss(count):
    projections = torch.ones(2 * count, 128)
    loss = nt_xent_loss(projections)
    assert loss.item() == pytest.approx(math.log(2 * count - 1))


def test_nt_xent_uses_both_directions_and_excludes_self_similarity():
    projections = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 2.0],
            [-1.0, -1.0],
            [3.0, 0.5],
            [0.5, 1.0],
            [-0.9, -0.2],
        ],
        requires_grad=True,
    )
    normalized = F.normalize(projections.detach(), dim=1)
    logits = normalized @ normalized.T / 0.2
    targets = [3, 4, 5, 0, 1, 2]
    expected = torch.stack(
        [
            torch.logsumexp(logits[i, [j for j in range(6) if j != i]], dim=0)
            - logits[i, target]
            for i, target in enumerate(targets)
        ]
    ).mean()
    loss = nt_xent_loss(projections)
    torch.testing.assert_close(loss, expected)
    scaled = projections.detach() * torch.arange(1, 7).unsqueeze(1)
    torch.testing.assert_close(nt_xent_loss(scaled), loss.detach())
    loss.backward()
    assert torch.isfinite(projections.grad).all()
    assert torch.all(projections.grad.norm(dim=1) > 0)


@pytest.mark.parametrize("shape", [(2, 128), (5, 128), (4, 2, 2)])
def test_nt_xent_rejects_invalid_pair_matrices(shape):
    with pytest.raises(ValueError, match="N >= 2"):
        nt_xent_loss(torch.ones(shape))


@pytest.mark.parametrize("temperature", [0.0, -0.2, float("nan")])
def test_nt_xent_rejects_invalid_temperature(temperature):
    with pytest.raises(ValueError, match="Temperature"):
        nt_xent_loss(torch.ones(4, 2), temperature)


def test_training_updates_both_modules_and_skips_singletons():
    torch.manual_seed(7)
    first = torch.randn(5, 3, 4, 4)
    second = first + 0.1 * torch.randn_like(first)
    loader = DataLoader(TensorDataset(first, second), batch_size=2)
    encoder = nn.Sequential(
        nn.Flatten(), nn.Linear(48, 8), nn.BatchNorm1d(8), nn.ReLU()
    ).eval()
    head = nn.Linear(8, 4).eval()
    baseline = deepcopy(encoder).requires_grad_(False).eval()
    before = deepcopy(encoder.state_dict())
    head_before = deepcopy(head.state_dict())
    seen = []

    def capture_input(module, inputs):
        seen.append(inputs[0].detach().clone())

    encoder.register_forward_pre_hook(capture_input)
    logged = []
    history = fine_tune_sscl(
        encoder, head, loader, epochs=2, on_epoch=logged.append
    )

    assert history == logged
    assert [row.epoch for row in history] == [1, 2]
    assert [row.images for row in history] == [4, 4]
    assert [row.batches for row in history] == [2, 2]
    assert all(math.isfinite(row.loss) for row in history)
    torch.testing.assert_close(seen[0], torch.cat((first[:2], second[:2])))
    assert encoder.training and head.training
    assert encoder[2].num_batches_tracked.item() == 4
    assert not torch.equal(encoder[1].weight, before["1.weight"])
    assert not torch.equal(head.weight, head_before["weight"])
    for key, value in baseline.state_dict().items():
        torch.testing.assert_close(value, before[key])
    assert not baseline.training


def test_training_requires_at_least_one_batch_with_negatives():
    view = torch.ones(1, 2)
    loader = DataLoader(TensorDataset(view, view), batch_size=2)
    with pytest.raises(ValueError, match="at least two images"):
        fine_tune_sscl(nn.Linear(2, 4), nn.Linear(4, 2), loader, epochs=1)
