"""Plot test accuracy against labeled fraction for the paper figure.

Reads the finished W&B runs of the probe-full-labels experiment and draws
one subplot per dataset. Color marks the probe (tab:blue for logistic
regression, tab:orange for KNN). Line style marks the encoder (solid for
SSCL, dashed for the frozen ImageNet baseline).
"""

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import wandb  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from cpsc5800project.utils.path import resolve_dotenv_file  # noqa: E402

EXPERIMENT = "2026-12-03_probe-full-labels"
PROBES = {
    "logreg-raw": ("Logistic regression", "tab:blue"),
    "knn-cosine": ("KNN", "tab:orange"),
}
ENCODERS = {"sscl": ("SSCL", "-"), "baseline": ("Base.", (0, (2, 1.2)))}
DATASETS = {"eurosat": "EuroSAT RGB", "pathmnist": "PathMNIST"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("notes/paper/report/figures/label_fraction.pdf"),
    )
    return parser.parse_args()


def load_selected() -> dict:
    """Return test accuracy keyed by (dataset, variant, encoder, fraction)."""
    load_dotenv(resolve_dotenv_file())
    project = f"{os.environ['WANDB_ENTITY']}/{os.environ['WANDB_PROJECT']}"
    runs = wandb.Api().runs(
        project, filters={"group": EXPERIMENT, "state": "finished"}
    )
    scores = {}
    for run in runs:
        dataset = run.config.get("dataset")
        if dataset is None:
            continue
        for row in run.scan_history():
            if row.get("record_type") != "selected_probe":
                continue
            if row.get("test_accuracy") is None:
                continue
            key = (
                dataset,
                row["variant"],
                row["encoder"],
                float(row["label_fraction"]),
            )
            scores[key] = 100 * row["test_accuracy"]
    return scores


def main() -> None:
    args = parse_args()
    scores = load_selected()
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), sharey=True)
    for ax, (dataset, title) in zip(axes, DATASETS.items()):
        for variant, (probe, color) in PROBES.items():
            for encoder, (name, style) in ENCODERS.items():
                points = sorted(
                    (fraction, value)
                    for (d, v, e, fraction), value in scores.items()
                    if (d, v, e) == (dataset, variant, encoder)
                )
                if not points:
                    continue
                ax.plot(
                    [100 * f for f, _ in points],
                    [v for _, v in points],
                    color=color,
                    linestyle=style,
                    marker="o",
                    markersize=3,
                    label=f"{probe} ({name})",
                )
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100])
        ax.set_xticklabels(["1%", "10%", "100%"])
        ax.set_xlabel("Labeled training data")
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].set_ylim(73, 100)
    for ax in axes:
        ax.legend(
            fontsize=5.5,
            loc="lower left",
            ncol=2,
            handlelength=2.6,
            columnspacing=0.8,
            handletextpad=0.4,
            borderpad=0.4,
        )
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight", pad_inches=0.02)
    for key in sorted(scores):
        print(key, round(scores[key], 2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
