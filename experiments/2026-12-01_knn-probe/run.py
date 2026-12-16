"""Classify frozen encoder embeddings with K-nearest neighbors."""

import argparse
import csv
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import sklearn
import torch

from cpsc5800project.data.eurosat import load_eurosat
from cpsc5800project.data.image_classification import DatasetSplits
from cpsc5800project.data.pathmnist import load_pathmnist
from cpsc5800project.data.probe_embeddings import (
    LabeledEmbeddings,
    load_paired_embeddings,
)
from cpsc5800project.training.knn import (
    DEFAULT_K_VALUES,
    DEFAULT_METRIC,
    METRICS,
    KNNSelection,
    KNNTrial,
    evaluate_knn,
    select_knn_probe,
    validate_knn_settings,
)
from cpsc5800project.training.probe_metrics import (
    METRIC_FIELDS,
    SCORE_FIELDS,
    score_record,
)
from cpsc5800project.utils.path import resolve_data_dir, resolve_root_dir

EXPERIMENT = "2026-12-01_knn-probe"
SOURCE_EXPERIMENT = "2026-11-25_resnet50-sscl"
FRACTIONS = (0.01, 0.10)
ENCODERS = ("baseline", "sscl")
TRIAL_FIELDS = (
    "encoder",
    "label_fraction",
    "train_count",
    "metric",
    "k",
    *(f"val_{field}" for field in SCORE_FIELDS),
)


def _source_config(directory: Path) -> dict:
    """Reuse the source dataset and split seed, rejecting partial runs."""
    config = json.loads((directory / "config.json").read_text())
    if (
        not isinstance(config, dict)
        or config.get("experiment") != SOURCE_EXPERIMENT
        or config.get("dataset") not in ("eurosat", "pathmnist")
        or type(config.get("seed")) is not int
    ):
        raise ValueError("Expected a ResNet-50 SSCL run config.")
    if config.get("limit_images") is not None:
        raise ValueError("KNN probes require complete SSCL embeddings.")
    return config


def _git_config() -> dict:
    """Record the code revision and working-tree status."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=resolve_root_dir(), text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=resolve_root_dir(),
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return {"code_commit": None, "code_dirty": None}
    return {"code_commit": commit, "code_dirty": bool(status.strip())}


def _write_json(path: Path, value: dict) -> None:
    with path.open("x") as file:
        json.dump(value, file, indent=2)
        file.write("\n")


def _labeled_inputs(
    directory: Path, splits: DatasetSplits, label_seed: int
) -> tuple[dict[float, LabeledEmbeddings], LabeledEmbeddings]:
    """Use the same stratified subsets as the linear-probe experiment."""
    train = load_paired_embeddings(
        directory / "train_embeddings.pt", splits.train
    )
    labeled = {
        fraction: train.select(splits.labeled_train(fraction, seed=label_seed))
        for fraction in FRACTIONS
    }
    val = load_paired_embeddings(directory / "val_embeddings.pt", splits.val)
    return labeled, val.select(splits.val)


def _trial_row(
    encoder: str,
    fraction: float,
    train_count: int,
    metric: str,
    trial: KNNTrial,
) -> dict:
    return {
        "encoder": encoder,
        "label_fraction": fraction,
        "train_count": train_count,
        "metric": metric,
        "k": trial.k,
        **score_record(trial.validation, "val"),
    }


def _fit_probes(
    args: argparse.Namespace,
    labeled: dict[float, LabeledEmbeddings],
    val: LabeledEmbeddings,
    run,
) -> dict[tuple[float, str], KNNSelection]:
    """Select a neighbor count independently for each comparison."""
    selections = {}
    path = args.output_dir / "validation_trials.csv"
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=TRIAL_FIELDS)
        writer.writeheader()
        for fraction, train in labeled.items():
            for encoder in ENCODERS:

                def log_trial(trial: KNNTrial) -> None:
                    row = _trial_row(
                        encoder,
                        fraction,
                        len(train.targets),
                        args.metric,
                        trial,
                    )
                    writer.writerow(row)
                    file.flush()
                    print(
                        f"{encoder} {fraction:.0%} k={trial.k}: "
                        f"val_accuracy={row['val_accuracy']} "
                        f"val_macro_f1={row['val_macro_f1']} "
                        f"val_macro_precision={row['val_macro_precision']} "
                        f"val_macro_recall={row['val_macro_recall']}",
                        flush=True,
                    )
                    if run is not None:
                        run.log({"record_type": "validation_trial", **row})

                selections[fraction, encoder] = select_knn_probe(
                    getattr(train, encoder),
                    train.targets,
                    getattr(val, encoder),
                    val.targets,
                    k_values=args.k_values,
                    metric=args.metric,
                    on_trial=log_trial,
                )
    return selections


def _save_selected_probes(
    directory: Path,
    selections: dict[tuple[float, str], KNNSelection],
    labeled: dict[float, LabeledEmbeddings],
    metric: str,
    test: LabeledEmbeddings | None,
    run,
) -> list[dict]:
    """Save labeled reference sets and optionally evaluate on test."""
    probe_dir = directory / "probes"
    probe_dir.mkdir()
    results = []
    for (fraction, encoder), selected in selections.items():
        train = labeled[fraction]
        checkpoint = probe_dir / f"{encoder}_{round(100 * fraction)}pct.pt"
        torch.save(
            {
                "reference_features": getattr(train, encoder).float(),
                "reference_targets": train.targets,
                "source_indices": torch.tensor(
                    train.source_indices, dtype=torch.long
                ),
                "k": selected.trial.k,
                "metric": metric,
                "weights": "uniform",
            },
            checkpoint,
        )
        row = _trial_row(
            encoder, fraction, len(train.targets), metric, selected.trial
        )
        row["checkpoint"] = str(checkpoint.relative_to(directory))
        if test is not None:
            score = evaluate_knn(
                selected.classifier, getattr(test, encoder), test.targets
            )
            row.update(score_record(score, "test"))
        results.append(row)
        if run is not None:
            run.log({"record_type": "selected_probe", **row})
    return results


def run_experiment(args: argparse.Namespace) -> None:
    """Fit KNN reference sets without loading or training either encoder."""
    source = _source_config(args.embedding_dir)
    args.k_values = validate_knn_settings(args.k_values, args.metric)
    dataset = source["dataset"]
    split_seed = source.get("split_seed", source["seed"])
    label_seed = split_seed if args.label_seed is None else args.label_seed
    if args.output_dir is None:
        run_id = os.environ.get("SLURM_JOB_ID") or datetime.now(
            timezone.utc
        ).strftime("local-%Y%m%d-%H%M%S-%f")
        args.output_dir = (
            resolve_root_dir()
            / "experiments"
            / EXPERIMENT
            / "results"
            / dataset
            / run_id
        )
    if args.output_dir.resolve().is_relative_to(resolve_data_dir().resolve()):
        raise ValueError("Probe outputs must not be in the data directory.")
    if args.output_dir.exists():
        raise FileExistsError(f"Output directory exists: {args.output_dir}")

    loaders = {"eurosat": load_eurosat, "pathmnist": load_pathmnist}
    splits = loaders[dataset](
        root=args.data_root, seed=split_seed, download=False
    )
    labeled, val = _labeled_inputs(args.embedding_dir, splits, label_seed)
    validate_knn_settings(
        args.k_values,
        args.metric,
        train_count=min(len(data.targets) for data in labeled.values()),
    )
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(
        experiment=EXPERIMENT,
        dataset=dataset,
        split_seed=split_seed,
        label_seed=label_seed,
        label_fractions=list(FRACTIONS),
        classes=list(splits.classes),
        classifier="knn",
        algorithm="brute",
        weights="uniform",
        classification_metrics=list(METRIC_FIELDS),
        selection_metric="val_accuracy",
        macro_zero_division=0,
        source_config=source,
        sklearn_version=sklearn.__version__,
        **_git_config(),
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    _write_json(args.output_dir / "config.json", config)
    _write_json(
        args.output_dir / "labeled_indices.json",
        {
            f"{fraction:.0%}": data.source_indices
            for fraction, data in labeled.items()
        },
    )

    run = None
    if args.real:
        from cpsc5800project.utils.wandb import create_slurm_config, init_run

        os.environ["WANDB_MODE"] = "online"
        run = init_run(
            argparse.Namespace(**config, wandb_mode="online"),
            job_type="evaluate",
            name=f"{dataset}-{args.output_dir.name}",
            group=args.wandb_group,
            config=create_slurm_config(),
        )

    try:
        selections = _fit_probes(args, labeled, val, run)
        test = None
        if args.evaluate_test:
            # Select every k before reading test embeddings.
            test = load_paired_embeddings(
                args.embedding_dir / "test_embeddings.pt", splits.test
            ).select(splits.test)
        results = _save_selected_probes(
            args.output_dir, selections, labeled, args.metric, test, run
        )
        _write_json(
            args.output_dir / "summary.json",
            {
                "dataset": dataset,
                "test_evaluated": args.evaluate_test,
                "probes": results,
            },
        )
    except BaseException:
        if run is not None:
            run.finish(exit_code=1)
        raise
    else:
        if run is not None:
            run.finish()
    print(f"KNN probes complete: {args.output_dir}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embedding-dir",
        type=Path,
        required=True,
        help="Completed SSCL run directory containing config and embeddings.",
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
    parser.add_argument(
        "--label-seed",
        type=int,
        help="Labeled subset seed (default: source split seed).",
    )
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=DEFAULT_K_VALUES,
        help="Positive neighbor counts for validation selection.",
    )
    parser.add_argument(
        "--metric",
        choices=METRICS,
        default=DEFAULT_METRIC,
        help="Distance metric (default: euclidean).",
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate selected probes after the search is finalized.",
    )
    parser.add_argument(
        "--wandb-group",
        default=EXPERIMENT,
        help="W&B run group (default: this experiment's name).",
    )
    parser.add_argument(
        "--real", action="store_true", help="Enable online W&B tracking."
    )
    run_experiment(parser.parse_args(argv))


if __name__ == "__main__":
    main()
