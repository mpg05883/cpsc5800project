"""Plot PathMNIST per-channel pixel intensity histograms for each split.

Reads the official ``pathmnist_64.npz`` release (read only) and writes the
paper figure. The histograms pool the pixels of every image in a split.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SPLITS = {"train": "Train", "val": "Val", "test": "Test"}
CHANNELS = ("Red", "Green", "Blue")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", type=Path, help="Path to pathmnist_64.npz.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("notes/paper/report/figures/rgb_histogram.pdf"),
    )
    return parser.parse_args()


def channel_histograms(images: np.ndarray, chunk: int = 5000) -> np.ndarray:
    """Return pixel counts with shape [3, 256] for uint8 images [N, H, W,
    3]."""
    counts = np.zeros((3, 256), dtype=np.int64)
    for start in range(0, len(images), chunk):
        pixels = images[start : start + chunk].reshape(-1, 3)
        for channel in range(3):
            counts[channel] += np.bincount(pixels[:, channel], minlength=256)
    return counts


def main() -> None:
    args = parse_args()
    data = np.load(args.npz)
    histograms = {}
    for split in SPLITS:
        images = data[f"{split}_images"]
        print(f"Reading {len(images)} {split} images.", flush=True)
        histograms[split] = channel_histograms(images)
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.3), sharey=True)
    x = np.arange(256) / 255.0
    for channel, ax in enumerate(axes):
        for split, label in SPLITS.items():
            counts = histograms[split][channel]
            ax.plot(x, counts / counts.sum(), lw=1.2, label=label)
        ax.set_title(CHANNELS[channel], fontsize=9)
        ax.set_xlabel("Pixel intensity")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper left", handlelength=1.6)
    axes[0].set_ylabel("Fraction of pixels")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
