"""Plot the UMAP projections of both datasets for the paper figure.

Reads the ``projection_points.csv`` and ``config.json`` files of finished
embedding-organization runs (for example, the downloaded W&B
``representation-results`` artifacts). Each row is one dataset, with the
baseline and SSCL projections side by side and one class legend to the
right of each row.
"""

import argparse
import csv
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TITLES = {"baseline": "Base", "sscl": "SSCL"}
DATASET_NAMES = {"eurosat": "EuroSAT RGB", "pathmnist": "PathMNIST"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eurosat-dir", type=Path, required=True)
    parser.add_argument("--pathmnist-dir", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("notes/paper/report/figures/umap.pdf"),
    )
    parser.add_argument("--method", default="umap")
    return parser.parse_args()


def load_run(run_dir: Path, method: str):
    """Return the class names and the projected points per encoder."""
    config = json.loads((run_dir / "config.json").read_text())
    points = {"baseline": ([], [], []), "sscl": ([], [], [])}
    with open(run_dir / "projection_points.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["method"] != method:
                continue
            xs, ys, labels = points[row["encoder"]]
            xs.append(float(row["x"]))
            ys.append(float(row["y"]))
            labels.append(int(row["class_id"]))
    return config["dataset"], config["classes"], points


def main() -> None:
    args = parse_args()
    runs = [
        load_run(args.eurosat_dir, args.method),
        load_run(args.pathmnist_dir, args.method),
    ]
    cmap = plt.get_cmap("tab10")
    fig, axes = plt.subplots(
        2, 2, figsize=(4.6, 3.3), gridspec_kw={"hspace": 0.05, "wspace": 0.05}
    )
    for row, (dataset, classes, points) in zip(axes, runs):
        for ax, encoder in zip(row, ("baseline", "sscl")):
            xs, ys, labels = points[encoder]
            ax.scatter(
                xs,
                ys,
                c=[cmap(label) for label in labels],
                s=14,
                alpha=0.85,
                linewidths=0,
            )
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(DATASET_NAMES[dataset], fontsize=10)
        handles = [
            plt.Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                markersize=5,
                color=cmap(index),
                label=textwrap.fill(name, 18, break_long_words=False),
            )
            for index, name in enumerate(classes)
        ]
        row[1].legend(
            handles=handles,
            fontsize=7,
            ncol=2,
            columnspacing=1.0,
            loc="center left",
            bbox_to_anchor=(1.03, 0.5),
            frameon=False,
        )
    for ax, encoder in zip(axes[0], ("baseline", "sscl")):
        ax.set_title(TITLES[encoder], fontsize=9)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
