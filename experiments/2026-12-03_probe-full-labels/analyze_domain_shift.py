"""Diagnose why probe scores differ between validation and test.

Reads one completed probe run (``results/<dataset>/<run-id>/``) and writes:

- ``color_stats.csv``: RGB statistics per partition and class.
- ``color_histograms.png``: pixel intensities for train, val and test.
- ``config.json``: inputs, seeds and code commit.
- ``class_scores.csv``: per-class recall, precision and main confusion for
  every saved probe on validation and test.

The probes are not refitted or reselected. Test data is read only if the
probe run already evaluated it. Use the output to explain results, never to
tune a model. It does not log to W&B.

Usage, from the repository root:

    uv run --locked python \\
        experiments/2026-12-03_probe-full-labels/analyze_domain_shift.py \\
        --probe-dir experiments/2026-12-03_probe-full-labels/results/\\
pathmnist/RUN_ID
"""

import argparse
import csv
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from cpsc5800project.analysis.domain_shift import (  # noqa: E402
    CHANNELS,
    class_rows,
    color_rows,
    image_colors,
)
from cpsc5800project.data.eurosat import load_eurosat  # noqa: E402
from cpsc5800project.data.pathmnist import load_pathmnist  # noqa: E402
from cpsc5800project.data.probe_embeddings import (  # noqa: E402
    load_paired_embeddings,
)
from cpsc5800project.training.knn import fit_knn  # noqa: E402
from cpsc5800project.training.scaling import Standardizer  # noqa: E402
from cpsc5800project.utils.path import (  # noqa: E402
    resolve_data_dir,
    resolve_root_dir,
)

EXPERIMENT = "2026-12-03_probe-full-labels"
SPLITS = ("train", "val", "test")
# Allows a few tied KNN votes to resolve differently on another machine.
ACCURACY_TOLERANCE = 0.002


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _git_config() -> dict:
    """Record the code revision and whether the working tree is dirty."""
    try:
        root = resolve_root_dir()
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, text=True
        )
    except (OSError, subprocess.CalledProcessError):
        return {"code_commit": None, "code_dirty": None}
    return {"code_commit": commit, "code_dirty": bool(status.strip())}


def _colors(splits, names, output_dir: Path) -> list[dict]:
    rows = []
    figure, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    for split in names:
        view = getattr(splits, split)
        print(f"Reading {len(view)} {split} images.", flush=True)
        means, histogram = image_colors(view)
        rows += [{"split": split, **row} for row in color_rows(view, means)]
        for channel, axis in enumerate(axes):
            axis.plot(
                np.arange(256) / 255.0,
                histogram[channel] / histogram[channel].sum(),
                label=split,
            )
    for color, axis in zip(CHANNELS, axes):
        axis.set(title=color, xlabel="Pixel intensity")
        axis.legend()
    axes[0].set_ylabel("Fraction of pixels")
    figure.savefig(output_dir / "color_histograms.png", dpi=150)
    plt.close(figure)
    _write_csv(output_dir / "color_stats.csv", rows)
    return rows


def _predict(probe: dict, row: dict, train, features) -> np.ndarray:
    """Apply a saved probe. KNN rebuilds its references from ``train``."""
    if "scaler_mean" in probe:
        scaler = Standardizer(probe["scaler_mean"], probe["scaler_std"])
        features = scaler.transform(features)
    if row["variant"].startswith("logreg"):
        logits = features.double() @ probe["weight"].T + probe["bias"]
        return probe["classes"][logits.argmax(dim=1)].numpy()
    classifier = fit_knn(
        getattr(train, row["encoder"]),
        train.targets,
        k=probe["k"],
        metric=probe["metric"],
    )
    return classifier.predict(features.float().numpy())


def _class_scores(
    probe_dir: Path,
    summary: dict,
    embedding_dir: Path,
    splits,
    label_seed: int,
    names: tuple[str, ...],
) -> list[dict]:
    embeddings = {
        split: load_paired_embeddings(
            embedding_dir / f"{split}_embeddings.pt", getattr(splits, split)
        )
        for split in names
    }
    evaluation = {
        split: embeddings[split].select(getattr(splits, split))
        for split in names
        if split != "train"
    }
    labeled = {}
    rows = []
    for row in summary["probes"]:
        probe = torch.load(probe_dir / row["checkpoint"], weights_only=True)
        fraction = row["label_fraction"]
        if fraction not in labeled:
            labeled[fraction] = embeddings["train"].select(
                splits.labeled_train(fraction, seed=label_seed)
            )
        train = labeled[fraction]
        if "source_indices" in probe and (
            tuple(probe["source_indices"].tolist()) != train.source_indices
        ):
            raise RuntimeError(
                f"Reference images of {row['checkpoint']} do not match."
            )
        for split, data in evaluation.items():
            predictions = _predict(
                probe, row, train, getattr(data, row["encoder"])
            )
            targets = data.targets.numpy()
            accuracy = float((predictions == targets).mean())
            saved = row.get(f"{split}_accuracy")
            if (
                saved is not None
                and abs(accuracy - saved) > ACCURACY_TOLERANCE
            ):
                raise RuntimeError(
                    f"{row['checkpoint']} {split} accuracy {accuracy:.4f} "
                    f"does not match the saved {saved:.4f}. Check that "
                    "--embedding-dir is the source of this probe run."
                )
            keys = {
                "variant": row["variant"],
                "encoder": row["encoder"],
                "label_fraction": fraction,
                "split": split,
            }
            rows += [
                {**keys, **scores}
                for scores in class_rows(targets, predictions, splits.classes)
            ]
        print(f"Scored {row['checkpoint']}", flush=True)
    return rows


def _print_summary(colors: list[dict], scores: list[dict]) -> None:
    print("\nMean image color (all images)")
    for row in colors:
        if row["class_name"] == "all":
            values = " ".join(f"{row[f'{c}_mean']:.3f}" for c in CHANNELS)
            print(f"  {row['split']:<5} RGB {values}")
    recall = {
        (row["encoder"], row["split"], row["class_name"]): row["recall"]
        for row in scores
        if row["variant"] == "logreg-raw" and row["label_fraction"] == 1.0
    }
    if not recall:
        return
    if not any(key[1] == "test" for key in recall):
        return
    print("\nRecall, logreg-raw, 100% labels (val -> test)")
    for name in dict.fromkeys(key[2] for key in recall):
        print(
            f"  {name[:40]:<40} "
            + "  ".join(
                f"{encoder} {recall[encoder, 'val', name]:.3f} -> "
                f"{recall[encoder, 'test', name]:.3f}"
                for encoder in ("baseline", "sscl")
            )
        )


def analyze(args: argparse.Namespace) -> None:
    """Write the color and per-class reports for one probe run."""
    config = json.loads((args.probe_dir / "config.json").read_text())
    dataset = config["dataset"]
    embedding_dir = args.embedding_dir or Path(config["embedding_dir"])
    if not embedding_dir.is_absolute():
        embedding_dir = resolve_root_dir() / embedding_dir
    if args.output_dir is None:
        run_id = os.environ.get("SLURM_JOB_ID") or datetime.now(
            timezone.utc
        ).strftime("local-%Y%m%d-%H%M%S-%f")
        args.output_dir = (
            resolve_root_dir()
            / "experiments"
            / EXPERIMENT
            / "results"
            / "domain-shift"
            / dataset
            / run_id
        )
    if args.output_dir.resolve().is_relative_to(resolve_data_dir().resolve()):
        raise ValueError("Outputs must not be in the data directory.")
    summary = json.loads((args.probe_dir / "summary.json").read_text())
    names = SPLITS if summary["test_evaluated"] else SPLITS[:-1]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    record = {
        "probe_dir": str(args.probe_dir),
        "embedding_dir": str(embedding_dir),
        "data_root": str(args.data_root),
        "dataset": dataset,
        "split_seed": config["split_seed"],
        "label_seed": config["label_seed"],
        **_git_config(),
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(record, indent=2) + "\n"
    )

    loaders = {"eurosat": load_eurosat, "pathmnist": load_pathmnist}
    splits = loaders[dataset](
        root=args.data_root, seed=config["split_seed"], download=False
    )
    # The cheaper check runs first, so a wrong input fails early.
    scores = _class_scores(
        args.probe_dir,
        summary,
        embedding_dir,
        splits,
        config["label_seed"],
        names,
    )
    _write_csv(args.output_dir / "class_scores.csv", scores)
    colors = _colors(splits, names, args.output_dir)
    _print_summary(colors, scores)
    print(f"Analysis complete: {args.output_dir}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--probe-dir",
        type=Path,
        required=True,
        help="Completed probe run directory containing summary.json.",
    )
    parser.add_argument(
        "--embedding-dir",
        type=Path,
        help="SSCL run directory (default: the one in the probe config).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=resolve_data_dir(),
        help="Parent directory of the existing dataset files.",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="New output directory."
    )
    analyze(parser.parse_args(argv))


if __name__ == "__main__":
    main()
