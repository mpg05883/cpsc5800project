"""Fit logistic regression and KNN probes at several label fractions."""

import argparse
import csv
import json
import math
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
    evaluate_knn,
    select_knn_probe,
    validate_knn_settings,
)
from cpsc5800project.training.linear_probe import (
    DEFAULT_C_VALUES,
    DEFAULT_MAX_ITER,
    evaluate_linear_probe,
    select_linear_probe,
    validate_probe_settings,
)
from cpsc5800project.training.probe_metrics import (
    METRIC_FIELDS,
    SCORE_FIELDS,
    score_record,
)
from cpsc5800project.training.scaling import Standardizer, fit_standardizer
from cpsc5800project.utils.path import resolve_data_dir, resolve_root_dir

EXPERIMENT = "2026-12-03_probe-full-labels"
SOURCE_EXPERIMENT = "2026-11-25_resnet50-sscl"
DEFAULT_FRACTIONS = (0.01, 0.10, 1.0)
ENCODERS = ("baseline", "sscl")
# Each variant is (probe, distance or feature scaling).
VARIANTS = {
    "logreg-raw": ("logreg", "raw"),
    "logreg-scaled": ("logreg", "scaled"),
    "knn-euclidean": ("knn", "euclidean"),
    "knn-cosine": ("knn", "cosine"),
}
TRIAL_FIELDS = (
    "variant",
    "encoder",
    "label_fraction",
    "train_count",
    "param",
    "value",
    "converged",
    "iterations",
    *(f"val_{field}" for field in SCORE_FIELDS),
)


def _label(fraction: float) -> str:
    """Name a fraction for keys and files, such as 1, 10, 100 or 0.5."""
    return f"{100 * fraction:.6g}"


def _source_config(directory: Path) -> dict:
    """Reuse the source run's dataset and split seed; reject partial runs."""
    config = json.loads((directory / "config.json").read_text())
    if (
        not isinstance(config, dict)
        or config.get("experiment") != SOURCE_EXPERIMENT
        or config.get("dataset") not in ("eurosat", "pathmnist")
        or type(config.get("seed")) is not int
    ):
        raise ValueError("Expected a ResNet-50 SSCL run config.")
    if config.get("limit_images") is not None:
        raise ValueError("Probes require complete SSCL embeddings.")
    return config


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


def _write_json(path: Path, value: dict) -> None:
    with path.open("x") as file:
        json.dump(value, file, indent=2)
        file.write("\n")


def _labeled_inputs(
    directory: Path,
    splits: DatasetSplits,
    label_seed: int,
    fractions: tuple[float, ...],
) -> tuple[dict[float, LabeledEmbeddings], LabeledEmbeddings]:
    """Select each labeled subset once for both encoders and all probes."""
    train = load_paired_embeddings(
        directory / "train_embeddings.pt", splits.train
    )
    labeled = {
        fraction: train.select(splits.labeled_train(fraction, seed=label_seed))
        for fraction in fractions
    }
    val = load_paired_embeddings(directory / "val_embeddings.pt", splits.val)
    return labeled, val.select(splits.val)


def _prepare(
    variant: str,
    train: torch.Tensor,
    others: dict[str, torch.Tensor],
) -> tuple[Standardizer | None, torch.Tensor, dict[str, torch.Tensor]]:
    """Standardize with training statistics only, for scaled variants."""
    if VARIANTS[variant][1] != "scaled":
        return None, train, others
    scaler = fit_standardizer(train)
    return (
        scaler,
        scaler.transform(train),
        {name: scaler.transform(value) for name, value in others.items()},
    )


def _row(variant, encoder, fraction, train_count, val_count, trial) -> dict:
    """Describe one hyperparameter candidate in the shared CSV layout."""
    if VARIANTS[variant][0] == "logreg":
        extra = {
            "param": "c",
            "value": trial.c,
            "converged": trial.converged,
            "iterations": trial.iterations,
        }
    else:
        extra = {
            "param": "k",
            "value": trial.k,
            "converged": True,
            "iterations": None,
        }
    return {
        "variant": variant,
        "encoder": encoder,
        "label_fraction": fraction,
        "train_count": train_count,
        **extra,
        **score_record(trial.validation, "val"),
        "val_count": val_count,
    }


def _fit_cells(
    args: argparse.Namespace,
    labeled: dict[float, LabeledEmbeddings],
    val: LabeledEmbeddings,
    run,
) -> dict[tuple[str, float, str], tuple]:
    """Select one probe per variant, fraction and encoder on validation."""
    selections = {}
    with (args.output_dir / "validation_trials.csv").open(
        "x", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=TRIAL_FIELDS)
        writer.writeheader()
        for variant in args.variants:
            probe, mode = VARIANTS[variant]
            for fraction, train in labeled.items():
                for encoder in ENCODERS:
                    scaler, train_x, others = _prepare(
                        variant,
                        getattr(train, encoder),
                        {"val": getattr(val, encoder)},
                    )

                    def log_trial(trial, **ids) -> None:
                        row = _row(
                            variant,
                            encoder,
                            fraction,
                            len(train.targets),
                            len(val.targets),
                            trial,
                        )
                        writer.writerow(row)
                        file.flush()
                        print(
                            f"{variant} {encoder} {_label(fraction)}% "
                            f"{row['param']}={row['value']:g}: "
                            f"val_accuracy={row['val_accuracy']} "
                            f"val_macro_f1={row['val_macro_f1']}",
                            flush=True,
                        )
                        if run is not None:
                            run.log({"record_type": "validation_trial", **row})

                    if probe == "logreg":
                        selected = select_linear_probe(
                            train_x,
                            train.targets,
                            others["val"],
                            val.targets,
                            c_values=args.c_values,
                            max_iter=args.max_iter,
                            on_trial=log_trial,
                        )
                    else:
                        selected = select_knn_probe(
                            train_x,
                            train.targets,
                            others["val"],
                            val.targets,
                            k_values=args.k_values,
                            metric=mode,
                            on_trial=log_trial,
                        )
                    selections[variant, fraction, encoder] = (selected, scaler)
    return selections


def _save_selected(
    directory: Path,
    selections: dict,
    labeled: dict[float, LabeledEmbeddings],
    val_count: int,
    test: LabeledEmbeddings | None,
    run,
) -> list[dict]:
    """Save selected probes and optionally score the untouched test set."""
    probe_dir = directory / "probes"
    probe_dir.mkdir()
    results = []
    for (variant, fraction, encoder), (selected, scaler) in selections.items():
        probe, mode = VARIANTS[variant]
        classifier = selected.classifier
        train = labeled[fraction]
        checkpoint = (
            probe_dir / f"{variant}_{encoder}_{_label(fraction)}pct.pt"
        )
        if probe == "logreg":
            payload = {
                "weight": torch.tensor(classifier.coef_),
                "bias": torch.tensor(classifier.intercept_),
                "classes": torch.tensor(classifier.classes_),
                "c": selected.trial.c,
            }
        else:
            # Reference features are rebuilt from the embeddings and these
            # indices. Saving them would copy up to 737 MB per probe.
            payload = {
                "source_indices": torch.tensor(
                    train.source_indices, dtype=torch.long
                ),
                "k": selected.trial.k,
                "metric": mode,
                "weights": "uniform",
            }
        if scaler is not None:
            payload.update(scaler_mean=scaler.mean, scaler_std=scaler.std)
        torch.save(payload, checkpoint)
        row = _row(
            variant,
            encoder,
            fraction,
            len(train.targets),
            val_count,
            selected.trial,
        )
        row["checkpoint"] = str(checkpoint.relative_to(directory))
        if test is not None:
            features = getattr(test, encoder)
            if scaler is not None:
                features = scaler.transform(features)
            evaluate = (
                evaluate_linear_probe if probe == "logreg" else evaluate_knn
            )
            score = evaluate(classifier, features, test.targets)
            row.update(score_record(score, "test"))
        results.append(row)
        if run is not None:
            run.log({"record_type": "selected_probe", **row})
    return results


def _check_fractions(fractions: list[float]) -> tuple[float, ...]:
    if (
        not fractions
        or any(not math.isfinite(f) or not 0 < f <= 1 for f in fractions)
        or len({_label(f) for f in fractions}) != len(fractions)
    ):
        raise ValueError("Fractions must be unique and in (0, 1].")
    return tuple(sorted(fractions))


def run_experiment(args: argparse.Namespace) -> None:
    """Fit probes without loading or updating either encoder."""
    source = _source_config(args.embedding_dir)
    args.c_values = validate_probe_settings(args.c_values, args.max_iter)
    args.k_values = validate_knn_settings(args.k_values)
    args.fractions = _check_fractions(args.fractions)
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
    labeled, val = _labeled_inputs(
        args.embedding_dir, splits, label_seed, args.fractions
    )
    validate_knn_settings(
        args.k_values,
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
        label_fractions=list(args.fractions),
        classes=list(splits.classes),
        logreg={"solver": "lbfgs", "penalty": "l2", "fit_intercept": True},
        knn={"algorithm": "brute", "weights": "uniform"},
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
            f"{_label(fraction)}%": data.source_indices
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
        selections = _fit_cells(args, labeled, val, run)
        test = None
        if args.evaluate_test:
            # Every hyperparameter is selected before test embeddings load.
            test = load_paired_embeddings(
                args.embedding_dir / "test_embeddings.pt", splits.test
            ).select(splits.test)
        results = _save_selected(
            args.output_dir, selections, labeled, len(val.targets), test, run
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
    print(f"Probes complete: {args.output_dir}", flush=True)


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
        "--fractions",
        type=float,
        nargs="+",
        default=DEFAULT_FRACTIONS,
        help="Labeled training fractions in (0, 1].",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=tuple(VARIANTS),
        default=tuple(VARIANTS),
        help="Probe variants to fit (default: all four).",
    )
    parser.add_argument(
        "--c-values",
        type=float,
        nargs="+",
        default=DEFAULT_C_VALUES,
        help="Positive inverse L2 strengths for validation selection.",
    )
    parser.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER)
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=DEFAULT_K_VALUES,
        help="Positive neighbor counts for validation selection.",
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate selected probes on test after the search is finalized.",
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
