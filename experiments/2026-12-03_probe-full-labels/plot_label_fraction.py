"""Plot test accuracy against labeled fraction for the paper figure.

Reads the finished W&B runs of the probe-full-labels experiment (seed 42)
and of its multi-seed rerun (seeds 43-46), and draws one subplot per dataset
with the mean over seeds and a band of one standard deviation. Color marks
the probe (tab:blue for logistic regression, tab:orange for KNN). Line style
marks the encoder (solid for SSCL, dashed for the frozen ImageNet
baseline).
"""

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import wandb  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from cpsc5800project.utils.path import resolve_dotenv_file  # noqa: E402

EXPERIMENT = "2026-12-03_probe-full-labels"
MULTI_SEED = "2026-12-15_multi-seed-rerun"
SEEDS = [42, 43, 44, 45, 46]
PROBES = {
    "logreg-scaled": ("Logistic regression", "tab:blue"),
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


def load_selected(metric: str = "test_accuracy") -> dict:
    """Return ``metric`` (in percent) per seed, keyed by (dataset, variant,
    encoder, fraction)."""
    load_dotenv(resolve_dotenv_file())
    project = f"{os.environ['WANDB_ENTITY']}/{os.environ['WANDB_PROJECT']}"
    api = wandb.Api()
    scores, seen = {}, set()
    for group, seeds in (
        (f"{MULTI_SEED}/{EXPERIMENT}", SEEDS),
        (EXPERIMENT, SEEDS[:1]),
    ):
        runs = api.runs(
            project,
            filters={"group": group, "state": "finished"},
            order="-created_at",
        )
        for run in runs:
            dataset = run.config.get("dataset")
            seed = run.config.get("label_seed")
            if dataset is None or seed not in seeds:
                continue
            if run.config.get("split_seed") != 42:
                continue
            source_config = run.config.get("source_config") or {}
            if source_config.get("seed") != seed:
                continue
            if (dataset, seed) in seen:
                continue
            rows = [
                row
                for row in run.scan_history()
                if row.get("record_type") == "selected_probe"
                and row.get(metric) is not None
            ]
            if not rows:
                continue
            seen.add((dataset, seed))
            for row in rows:
                key = (
                    dataset,
                    row["variant"],
                    row["encoder"],
                    float(row["label_fraction"]),
                )
                scores.setdefault(key, []).append(100 * row[metric])
    return scores


def main() -> None:
    args = parse_args()
    scores = load_selected()
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), sharey=True)
    for ax, (dataset, title) in zip(axes, DATASETS.items()):
        for variant, (probe, color) in PROBES.items():
            for encoder, (name, style) in ENCODERS.items():
                points = sorted(
                    (fraction, np.mean(values), np.std(values, ddof=1))
                    for (d, v, e, fraction), values in scores.items()
                    if (d, v, e) == (dataset, variant, encoder)
                )
                if not points:
                    continue
                x = np.array([100 * f for f, _, _ in points])
                mean = np.array([m for _, m, _ in points])
                std = np.array([s for _, _, s in points])
                ax.fill_between(
                    x, mean - std, mean + std, color=color, alpha=0.35, lw=0
                )
                ax.plot(
                    x,
                    mean,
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
        print(key, len(scores[key]), round(float(np.mean(scores[key])), 2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
