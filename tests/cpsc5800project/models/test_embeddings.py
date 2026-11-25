"""Verify raw features, frozen BatchNorm, and trainable probe inputs."""

from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cpsc5800project.models.embeddings import extract_frozen_embeddings


def test_extracts_aligned_raw_features_without_changing_encoders():
    torch.manual_seed(42)
    baseline = nn.Sequential(nn.Linear(3, 2048), nn.BatchNorm1d(2048))
    adapted = deepcopy(baseline)
    with torch.no_grad():
        adapted[0].bias.add_(1)
    baseline_before = deepcopy(baseline.state_dict())
    adapted_before = deepcopy(adapted.state_dict())

    def check_mode(module, inputs):
        assert torch.is_inference_mode_enabled()
        assert not module.training
        assert not any(p.requires_grad for p in module.parameters())

    baseline.register_forward_pre_hook(check_mode)
    adapted.register_forward_pre_hook(check_mode)
    images = torch.randn(5, 3)
    loader = DataLoader(
        TensorDataset(images, torch.arange(5)), batch_size=2, shuffle=False
    )
    features = extract_frozen_embeddings(baseline, adapted, loader)

    assert features.baseline.shape == features.sscl.shape == (5, 2048)
    assert features.baseline.device.type == features.sscl.device.type == "cpu"
    assert not features.baseline.requires_grad
    assert not features.sscl.requires_grad
    with torch.inference_mode():
        torch.testing.assert_close(features.baseline, baseline(images))
        torch.testing.assert_close(features.sscl, adapted(images))
    for key, value in baseline.state_dict().items():
        torch.testing.assert_close(value, baseline_before[key])
    for key, value in adapted.state_dict().items():
        torch.testing.assert_close(value, adapted_before[key])

    probe = nn.Linear(2048, 2)
    probe(features.baseline).sum().backward()
    assert probe.weight.grad is not None
    probe(features.sscl).sum().backward()


def test_rejects_projection_head_outputs():
    loader = DataLoader(
        TensorDataset(torch.ones(2, 128), torch.zeros(2)), batch_size=2
    )
    with pytest.raises(ValueError, match="2048"):
        extract_frozen_embeddings(nn.Identity(), nn.Identity(), loader)


def test_empty_split_still_has_feature_dimension():
    loader = DataLoader(
        TensorDataset(torch.empty(0, 3), torch.empty(0)), batch_size=2
    )
    features = extract_frozen_embeddings(nn.Identity(), nn.Identity(), loader)
    assert features.baseline.shape == features.sscl.shape == (0, 2048)
