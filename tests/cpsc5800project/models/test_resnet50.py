"""Check encoder initialization without downloading a checkpoint."""

from collections import OrderedDict

import torch
from torch import nn
from torchvision.models import ResNet50_Weights

from cpsc5800project.models import resnet50 as model_module


def test_initializes_independent_encoders_from_image_net(monkeypatch):
    original = nn.Sequential(
        OrderedDict(
            [
                ("bn", nn.BatchNorm1d(2048)),
                ("fc", nn.Linear(2048, 2)),
            ]
        )
    )
    checkpoints = []

    def fake_resnet50(*, weights):
        checkpoints.append(weights)
        return original

    monkeypatch.setattr(model_module, "resnet50", fake_resnet50)
    baseline, adapted = model_module.initialize_encoders()

    assert checkpoints == [ResNet50_Weights.IMAGENET1K_V2]
    assert isinstance(baseline.fc, nn.Identity)
    assert isinstance(adapted.fc, nn.Identity)
    assert not baseline.training
    assert adapted.training
    assert not any(p.requires_grad for p in baseline.parameters())
    assert all(p.requires_grad for p in adapted.parameters())
    for name, value in baseline.state_dict().items():
        other = adapted.state_dict()[name]
        torch.testing.assert_close(value, other)
        assert value.data_ptr() != other.data_ptr()
    with torch.no_grad():
        adapted.bn.weight.add_(1)
        adapted.bn.running_mean.add_(1)
    assert torch.all(baseline.bn.weight == 1)
    assert torch.all(baseline.bn.running_mean == 0)
    assert baseline(torch.ones(2, 2048)).shape == (2, 2048)


def test_projection_head_architecture_and_output_shape():
    head = model_module.build_projection_head()
    assert len(head) == 3
    assert isinstance(head[0], nn.Linear)
    assert isinstance(head[1], nn.ReLU)
    assert isinstance(head[2], nn.Linear)
    assert (head[0].in_features, head[0].out_features) == (2048, 2048)
    assert (head[2].in_features, head[2].out_features) == (2048, 128)
    assert sum(p.numel() for p in head.parameters()) == 4458624
    assert head(torch.randn(2, 2048)).shape == (2, 128)


def test_encoder_ablation_loads_the_requested_checkpoint(monkeypatch):
    checkpoints = []

    def fake_resnet50(*, weights):
        checkpoints.append(weights)
        return nn.Sequential(OrderedDict([("fc", nn.Linear(4, 2))]))

    monkeypatch.setattr(model_module, "resnet50", fake_resnet50)
    model_module.initialize_encoders(model_module.ENCODER_WEIGHTS["v1"])
    assert checkpoints == [ResNet50_Weights.IMAGENET1K_V1]
    assert model_module.ENCODER_WEIGHTS["v2"] is model_module.IMAGENET_WEIGHTS
