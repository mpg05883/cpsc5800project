"""Plot test accuracy for the probe ablations: feature scaling and distance.

Top row: `log-reg` on raw vs standardized features. Bottom row: `knn` with
Euclidean vs cosine distance. Lines show the mean test accuracy over seeds
(solid: SSCL, dashed: Base.) and bands show one standard deviation. Reads
finished runs from W&B (read only), like ``plot_label_fraction.py``.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from plot_label_fraction import DATASETS, ENCODERS, load_selected

ROWS = {
    "Logistic regression": [
        ("logreg-raw", "Raw", "0.5"),
        ("logreg-scaled", "Standardized", "tab:blue"),
    ],
    "KNN": [
        ("knn-euclidean", "Euclidean", "0.5"),
        ("knn-cosine", "Cosine", "tab:orange"),
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("notes/paper/report/figures/probe_ablation.pdf"),
    )
    return parser.parse_args()


def curve(scores: dict, dataset: str, variant: str, encoder: str):
    """Return label fractions (%), mean and std of test accuracy."""
    points = sorted(
        (100 * fraction, np.mean(values), np.std(values, ddof=1))
        for (d, v, e, fraction), values in scores.items()
        if (d, v, e) == (dataset, variant, encoder)
    )
    return [np.array(column) for column in zip(*points)]


def main() -> None:
    args = parse_args()
    scores = load_selected()
    fig, axes = plt.subplots(
        2, 2, figsize=(6.5, 3.8), sharex=True, sharey="row"
    )
    for r, (row_name, variants) in enumerate(ROWS.items()):
        for c, (dataset, title) in enumerate(DATASETS.items()):
            ax = axes[r, c]
            for variant, label, color in variants:
                for encoder, (name, style) in ENCODERS.items():
                    x, mean, std = curve(scores, dataset, variant, encoder)
                    ax.fill_between(
                        x,
                        mean - std,
                        mean + std,
                        color=color,
                        alpha=0.35,
                        lw=0,
                    )
                    ax.plot(
                        x,
                        mean,
                        color=color,
                        linestyle=style,
                        marker="o",
                        markersize=3,
                        label=f"{label} ({name})",
                    )
            ax.set_xscale("log")
            ax.grid(alpha=0.3)
            ax.legend(
                fontsize=5.5,
                loc="lower right",
                handlelength=2.6,
                borderpad=0.4,
                labelspacing=0.3,
            )
            if r == 0:
                ax.set_title(title, fontsize=9)
        axes[r, 0].set_ylabel(f"{row_name}\nTest accuracy (%)", fontsize=9)
    for ax in axes[1]:
        ax.set_xticks([1, 10, 100])
        ax.set_xticklabels(["1%", "10%", "100%"])
        ax.set_xlabel("Labeled training data")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
