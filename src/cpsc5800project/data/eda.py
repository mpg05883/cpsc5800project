"""Exploratory plots and summaries for RGB classification datasets."""

import csv
import random
from collections import Counter, defaultdict
from pathlib import Path
from textwrap import fill
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cpsc5800project.data.image_classification import (  # noqa: E402
    DatasetSplits,
    ImageClassificationDataset,
)

CHANNELS = ("red", "green", "blue")
PARTITIONS = ("train", "val", "test")
LABEL_BUDGETS = ("labeled_1pct", "labeled_10pct")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _save_figure(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _class_counts(
    name: str,
    classes: tuple[str, ...],
    views: dict[str, ImageClassificationDataset],
) -> list[dict[str, Any]]:
    rows = []
    for split, view in views.items():
        counts = Counter(view.targets)
        for label, class_name in enumerate(classes):
            count = counts[label]
            rows.append(
                {
                    "dataset": name,
                    "split": split,
                    "class_id": label,
                    "class_name": class_name,
                    "count": count,
                    "percent": 100 * count / len(view) if len(view) else 0,
                }
            )
    return rows


def _plot_class_counts(
    name: str,
    classes: tuple[str, ...],
    rows: list[dict[str, Any]],
    path: Path,
) -> None:
    fig, (distribution, budgets) = plt.subplots(
        1,
        2,
        figsize=(12, max(5, len(classes) * 0.58)),
        sharey=True,
        layout="constrained",
    )
    positions = np.arange(len(classes))
    colors = ("#0072B2", "#E69F00", "#009E73")
    for index, split in enumerate(PARTITIONS):
        values = [row["percent"] for row in rows if row["split"] == split]
        distribution.barh(
            positions + (index - 1) * 0.23,
            values,
            height=0.22,
            label=split.capitalize(),
            color=colors[index],
        )
    for index, split in enumerate(LABEL_BUDGETS):
        values = [row["count"] for row in rows if row["split"] == split]
        budgets.barh(
            positions + (index - 0.5) * 0.34,
            values,
            height=0.32,
            label=("1%", "10%")[index],
            color=colors[index],
        )
    distribution.set_yticks(positions, [fill(label, 23) for label in classes])
    distribution.invert_yaxis()
    distribution.set_xlabel("Share of partition (%)")
    distribution.set_title("Class distribution")
    budgets.set_xlabel("Number of labeled training images")
    budgets.set_title("Label budgets")
    for axis in (distribution, budgets):
        axis.legend(loc="best")
        axis.grid(axis="x", alpha=0.2)
        axis.set_axisbelow(True)
    fig.suptitle(name)
    _save_figure(fig, path)


def _sample_grid(
    name: str,
    train: ImageClassificationDataset,
    samples_per_class: int,
    seed: int,
    output_dir: Path,
) -> None:
    groups: dict[int, list[int]] = defaultdict(list)
    for index, label in enumerate(train.targets):
        groups[label].append(index)
    rng = random.Random(seed)
    fig, axes = plt.subplots(
        len(train.classes),
        samples_per_class,
        figsize=(samples_per_class * 1.45 + 2.8, len(train.classes) * 1.4),
        squeeze=False,
    )
    fig.subplots_adjust(left=0.27, right=0.98, top=0.94, bottom=0.02)
    fig.subplots_adjust(wspace=0.05, hspace=0.1)
    rows = []
    for label, class_name in enumerate(train.classes):
        candidates = groups[label]
        count = min(samples_per_class, len(candidates))
        indices = rng.sample(candidates, count)
        for axis in axes[label]:
            axis.axis("off")
        axes[label, 0].text(
            -0.12,
            0.5,
            fill(class_name, 23),
            ha="right",
            va="center",
            transform=axes[label, 0].transAxes,
            fontsize=9,
        )
        for col, index in enumerate(indices):
            image, _ = train[index]
            axes[label, col].imshow(image, interpolation="nearest")
            rows.append(
                {
                    "class_id": label,
                    "class_name": class_name,
                    "train_index": index,
                    "source_index": train.indices[index],
                }
            )
    fig.suptitle(f"{name}: training image examples")
    _save_figure(fig, output_dir / "sample_images.png")
    _write_csv(output_dir / "sample_images.csv", rows)


def _rgb_summary(
    name: str,
    train: ImageClassificationDataset,
    sample_count: int,
    seed: int,
    output_dir: Path,
) -> int:
    """Estimate RGB statistics using a uniform training-image sample."""
    indices = sorted(
        random.Random(seed).sample(
            range(len(train)), min(sample_count, len(train))
        )
    )
    histograms = np.zeros((3, 256), dtype=np.int64)
    for index in indices:
        image, _ = train[index]
        pixels = np.asarray(image)
        for channel in range(3):
            histograms[channel] += np.bincount(
                pixels[:, :, channel].ravel(), minlength=256
            )

    levels = np.arange(256) / 255.0
    stats = []
    histogram_rows = []
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for channel, color in enumerate(CHANNELS):
        counts = histograms[channel]
        total = int(counts.sum())
        frequencies = counts / total
        mean = float(np.dot(levels, frequencies))
        variance = float(np.dot((levels - mean) ** 2, frequencies))
        stats.append(
            {
                "channel": color,
                "mean": mean,
                "std": float(np.sqrt(variance)),
                "sample_images": len(indices),
                "pixels": total,
            }
        )
        histogram_rows.extend(
            {"channel": color, "intensity": value, "count": int(count)}
            for value, count in enumerate(counts)
        )
        ax.plot(levels, frequencies, color=color, label=color.capitalize())
    ax.set(
        title=f"{name}: RGB histogram ({len(indices):,} training images)",
        xlabel="Pixel intensity (0–1)",
        ylabel="Fraction of channel pixels",
    )
    ax.legend()
    ax.grid(alpha=0.2)
    _save_figure(fig, output_dir / "rgb_histogram.png")
    _write_csv(output_dir / "rgb_stats.csv", stats)
    _write_csv(output_dir / "rgb_histogram.csv", histogram_rows)
    _write_csv(
        output_dir / "rgb_sample_indices.csv",
        [
            {"train_index": index, "source_index": train.indices[index]}
            for index in indices
        ],
    )
    return len(indices)


def write_dataset_eda(
    name: str,
    splits: DatasetSplits,
    output_dir: Path,
    *,
    seed: int = 42,
    samples_per_class: int = 4,
    pixel_sample_count: int = 1000,
) -> dict[str, Any]:
    """Write descriptive counts, training-image grids, and RGB statistics.

    Validation and test contribute label counts only. Their images are
    never accessed. All image statistics use untransformed train images.
    """
    if samples_per_class < 1 or pixel_sample_count < 1:
        raise ValueError("Sample counts must be positive.")
    if not len(splits.train):
        raise ValueError("The training partition is empty.")
    views = {
        "train": splits.train,
        "val": splits.val,
        "test": splits.test,
        "labeled_1pct": splits.labeled_train(0.01, seed=seed),
        "labeled_10pct": splits.labeled_train(0.10, seed=seed),
    }
    counts = {split: len(view) for split, view in views.items()}
    counts["adaptation"] = len(splits.adaptation())
    rows = _class_counts(name, splits.classes, views)
    output_dir.mkdir(parents=True, exist_ok=False)
    _write_csv(output_dir / "class_counts.csv", rows)
    _write_csv(
        output_dir / "split_counts.csv",
        [{"split": split, "images": count} for split, count in counts.items()],
    )
    _plot_class_counts(name, splits.classes, rows, output_dir / "classes.png")
    _sample_grid(name, splits.train, samples_per_class, seed, output_dir)
    actual_count = _rgb_summary(
        name, splits.train, pixel_sample_count, seed, output_dir
    )
    return {
        "dataset": name,
        "seed": seed,
        "classes": list(splits.classes),
        "counts": counts,
        "rgb_sample_count": actual_count,
        "image_shape": [64, 64, 3],
    }
