"""Plot one image per dataset before and after preprocessing.

Columns show the original 64x64 image, the deterministic feature
extraction preprocessing, and two random SSCL augmented views. The
dataset files are only read. Point ``--data-root`` at a folder that holds
``EuroSAT`` and ``medmnist`` downloads.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from torchvision.datasets import EuroSAT  # noqa: E402

from cpsc5800project.data.contrastive import (  # noqa: E402
    training_augmentation,
)
from cpsc5800project.models.resnet50 import IMAGENET_WEIGHTS  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("notes/paper/report/figures/preprocessing_example.pdf"),
    )
    parser.add_argument("--eurosat-index", type=int, default=0)
    parser.add_argument("--pathmnist-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_pathmnist(root: Path):
    from medmnist import PathMNIST

    return PathMNIST(split="train", download=False, size=64, root=str(root))


def to_display(tensor: torch.Tensor, mean, std) -> torch.Tensor:
    """Undo ImageNet normalization so the image can be shown."""
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    return (tensor * std + mean).clamp(0, 1).permute(1, 2, 0)


def main() -> None:
    args = parse_args()
    preprocessing = IMAGENET_WEIGHTS.transforms()
    augment = training_augmentation()
    examples = {
        "EuroSAT RGB": EuroSAT(root=str(args.data_root), download=False)[
            args.eurosat_index
        ][0],
        "PathMNIST": load_pathmnist(args.data_root)[args.pathmnist_index][0],
    }
    titles = [
        "Original\n(64×64)",
        "Feature preprocessing\n(224×224)",
        "SSCL view 1\n(224×224)",
        "SSCL view 2\n(224×224)",
    ]
    torch.manual_seed(args.seed)
    fig, axes = plt.subplots(2, 4, figsize=(6.5, 3.5))
    for row, (name, image) in zip(axes, examples.items()):
        image = image.convert("RGB")
        panels = [
            image,
            to_display(
                preprocessing(image), preprocessing.mean, preprocessing.std
            ).numpy(),
            to_display(
                augment(image), preprocessing.mean, preprocessing.std
            ).numpy(),
            to_display(
                augment(image), preprocessing.mean, preprocessing.std
            ).numpy(),
        ]
        for ax, panel in zip(row, panels):
            ax.imshow(panel)
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(name, fontsize=8)
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=7)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
