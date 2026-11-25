"""ImageNet-supervised ResNet-50 encoders and an SSCL projection head."""

from copy import deepcopy

from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

ENCODER_DIM = 2048
PROJECTION_DIM = 128
IMAGENET_WEIGHTS = ResNet50_Weights.IMAGENET1K_V2


def initialize_encoders() -> tuple[nn.Module, nn.Module]:
    """Return independent frozen baseline and trainable SSCL encoders."""
    baseline = resnet50(weights=IMAGENET_WEIGHTS)
    baseline.fc = nn.Identity()
    sscl = deepcopy(baseline)
    baseline.requires_grad_(False).eval()
    sscl.requires_grad_(True).train()
    return baseline, sscl


def build_projection_head() -> nn.Sequential:
    """Map 2,048-dimensional encoder features to 128-dimensional vectors."""
    return nn.Sequential(
        nn.Linear(ENCODER_DIM, ENCODER_DIM),
        nn.ReLU(),
        nn.Linear(ENCODER_DIM, PROJECTION_DIM),
    )
