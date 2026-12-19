"""Analyze clustering and qualitative structure of frozen embeddings."""

import argparse
import csv
import json
import os
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import sklearn
import torch

from cpsc5800project.analysis.representation import (
    DEFAULT_MAX_ITER,
    DEFAULT_N_INIT,
    DEFAULT_PLOT_SAMPLES,
    ENCODERS,
    PROJECTIONS,
    evaluate_kmeans,
    fit_kmeans,
    project_embeddings,
    projection_settings,
    require_umap,
    sample_projection_rows,
    save_projection_plot,
)
from cpsc5800project.data.eurosat import load_eurosat
from cpsc5800project.data.pathmnist import load_pathmnist
from cpsc5800project.data.probe_embeddings import (
    LabeledEmbeddings,
    PairedEmbeddings,
    load_paired_embeddings,
)
from cpsc5800project.utils.path import resolve_data_dir, resolve_root_dir

EXPERIMENT = "2026-12-01_embedding-organization"
SOURCE_EXPERIMENT = "2026-11-25_resnet50-sscl"
PROJECTION_CHOICES = {
    "both": PROJECTIONS,
    "umap": ("umap",),
    "tsne": ("tsne",),
    "none": (),
}


def _source_config(directory: Path) -> dict:
    config = json.loads((directory / "config.json").read_text())
    if (
        not isinstance(config, dict)
        or config.get("experiment") != SOURCE_EXPERIMENT
        or config.get("dataset") not in ("eurosat", "pathmnist")
        or type(config.get("seed")) is not int
    ):
        raise ValueError("Expected a ResNet-50 SSCL run config.")
    if config.get("limit_images") is not None:
        raise ValueError("Analysis requires complete SSCL embeddings.")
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


def _fit_clusters(
    args: argparse.Namespace,
    train: PairedEmbeddings,
    n_clusters: int,
    seed: int,
) -> tuple[dict, dict]:
    """Fit only unlabeled training features and save the resulting centers."""
    directory = args.output_dir / "clusters"
    directory.mkdir()
    models = {}
    rows = {}
    for encoder in ENCODERS:
        print(f"Fitting K-means: {encoder}", flush=True)
        model = fit_kmeans(
            getattr(train, encoder),
            n_clusters=n_clusters,
            seed=seed,
            n_init=args.n_init,
            max_iter=args.max_iter,
        )
        models[encoder] = model
        checkpoint = directory / f"{encoder}_centroids.pt"
        torch.save(
            {
                "cluster_centers": torch.tensor(model.cluster_centers_),
                "n_clusters": n_clusters,
                "seed": seed,
            },
            checkpoint,
        )
        rows[encoder] = {
            "encoder": encoder,
            "n_clusters": n_clusters,
            "train_count": len(train.source_indices),
            "train_occupied_clusters": int(np.unique(model.labels_).size),
            "train_inertia": float(model.inertia_),
            "iterations": int(model.n_iter_),
            "checkpoint": str(checkpoint.relative_to(args.output_dir)),
        }
    return models, rows


def _score_partition(
    directory: Path,
    split: str,
    models: dict,
    data: LabeledEmbeddings,
    rows: dict,
) -> None:
    """Score fitted centers and record source-aligned cluster assignments."""
    fields = ("encoder", "source_index", "class_id", "cluster_id")
    path = directory / f"{split}_assignments.csv"
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for encoder, model in models.items():
            evaluation = evaluate_kmeans(
                model, getattr(data, encoder), data.targets
            )
            score = evaluation.score
            rows[encoder].update(
                {
                    f"{split}_ari": score.ari,
                    f"{split}_nmi": score.nmi,
                    f"{split}_count": score.count,
                }
            )
            writer.writerows(
                {
                    "encoder": encoder,
                    "source_index": index,
                    "class_id": label,
                    "cluster_id": cluster,
                }
                for index, label, cluster in zip(
                    data.source_indices,
                    data.targets.tolist(),
                    evaluation.assignments.tolist(),
                    strict=True,
                )
            )
            print(
                f"{encoder} {split}: ARI={score.ari:.6f} NMI={score.nmi:.6f}",
                flush=True,
            )


def _write_projections(
    directory: Path,
    dataset: str,
    val: LabeledEmbeddings,
    classes: tuple[str, ...],
    sample_rows: np.ndarray,
    methods: tuple[str, ...],
    seed: int,
) -> dict:
    """Fit both methods on the same sample, with labels for plot colors."""
    if not methods:
        return {
            "split": "val",
            "sample_count": 0,
            "methods": [],
            "figures": [],
        }
    sample = torch.tensor(sample_rows, dtype=torch.long)
    targets = val.targets.index_select(0, sample).tolist()
    indices = [val.source_indices[row] for row in sample_rows]
    _write_json(
        directory / "projection_indices.json",
        {"split": "val", "source_indices": indices},
    )
    features = {
        encoder: getattr(val, encoder).index_select(0, sample)
        for encoder in ENCODERS
    }
    figure_dir = directory / "figures"
    figure_dir.mkdir()
    figures = []
    fields = ("method", "encoder", "source_index", "class_id", "x", "y")
    with (directory / "projection_points.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for method in methods:
            print(f"Projecting validation embeddings: {method}", flush=True)
            coordinates = {
                encoder: project_embeddings(data, method, seed=seed)
                for encoder, data in features.items()
            }
            for encoder, points in coordinates.items():
                writer.writerows(
                    {
                        "method": method,
                        "encoder": encoder,
                        "source_index": index,
                        "class_id": label,
                        "x": float(point[0]),
                        "y": float(point[1]),
                    }
                    for index, label, point in zip(
                        indices, targets, points, strict=True
                    )
                )
            path = figure_dir / f"{method}.png"
            save_projection_plot(
                coordinates,
                targets,
                classes,
                method=method,
                dataset=dataset,
                path=path,
            )
            figures.append(str(path.relative_to(directory)))
    return {
        "split": "val",
        "sample_count": len(indices),
        "methods": list(methods),
        "figures": figures,
    }


def _log_results(run, directory: Path, rows: list[dict]) -> None:
    """Publish metrics and analysis artifacts only for an online run."""
    if run is None:
        return
    import wandb

    for row in rows:
        run.log({"record_type": "cluster_metrics", **row})
    artifact = wandb.Artifact(
        f"representation-{run.id}", type="representation-results"
    )
    artifact.add_dir(str(directory))
    run.log_artifact(artifact)


def run_experiment(args: argparse.Namespace) -> None:
    source = _source_config(args.embedding_dir)
    dataset = source["dataset"]
    split_seed = source.get("split_seed", source["seed"])
    seed = split_seed if args.analysis_seed is None else args.analysis_seed
    methods = PROJECTION_CHOICES[args.projections]
    if args.n_init <= 0 or args.max_iter <= 0:
        raise ValueError("n_init and max_iter must be positive.")
    if not 0 <= seed < 2**32:
        raise ValueError("Analysis seed must be in [0, 2**32).")
    if methods and args.plot_samples < 3:
        raise ValueError("Projection sampling requires at least three images.")
    if "umap" in methods:
        require_umap()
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
        raise ValueError("Analysis outputs must not be in the data directory.")
    if args.output_dir.exists():
        raise FileExistsError(f"Output directory exists: {args.output_dir}")

    loaders = {"eurosat": load_eurosat, "pathmnist": load_pathmnist}
    splits = loaders[dataset](
        root=args.data_root, seed=split_seed, download=False
    )
    train = load_paired_embeddings(
        args.embedding_dir / "train_embeddings.pt", splits.train
    )
    val = load_paired_embeddings(
        args.embedding_dir / "val_embeddings.pt", splits.val
    ).select(splits.val)
    sample_rows = (
        sample_projection_rows(len(val.targets), args.plot_samples, seed=seed)
        if methods
        else np.empty(0, dtype=np.int64)
    )
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(
        experiment=EXPERIMENT,
        dataset=dataset,
        split_seed=split_seed,
        analysis_seed=seed,
        classes=list(splits.classes),
        n_clusters=len(splits.classes),
        metric="euclidean",
        kmeans_init="k-means++",
        kmeans_algorithm="lloyd",
        nmi_average_method="arithmetic",
        projection_split="val",
        projection_sample_count=len(sample_rows),
        projection_settings={
            method: projection_settings(method, len(sample_rows), seed=seed)
            for method in methods
        },
        source_config=source,
        sklearn_version=sklearn.__version__,
        umap_version=version("umap-learn") if "umap" in methods else None,
        **_git_config(),
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    _write_json(args.output_dir / "config.json", config)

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
        models, rows = _fit_clusters(args, train, len(splits.classes), seed)
        _score_partition(args.output_dir, "val", models, val, rows)
        projections = _write_projections(
            args.output_dir,
            dataset,
            val,
            splits.classes,
            sample_rows,
            methods,
            seed,
        )
        if args.evaluate_test:
            # Fit centers and validation projections before reading test.
            test = load_paired_embeddings(
                args.embedding_dir / "test_embeddings.pt", splits.test
            ).select(splits.test)
            _score_partition(args.output_dir, "test", models, test, rows)
        results = list(rows.values())
        with (args.output_dir / "clustering_metrics.csv").open(
            "x", newline=""
        ) as file:
            writer = csv.DictWriter(file, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        _write_json(
            args.output_dir / "summary.json",
            {
                "dataset": dataset,
                "test_evaluated": args.evaluate_test,
                "clustering": results,
                "projections": projections,
            },
        )
        _log_results(run, args.output_dir, results)
    except BaseException:
        if run is not None:
            run.finish(exit_code=1)
        raise
    else:
        if run is not None:
            run.finish()
    print(f"Embedding analysis complete: {args.output_dir}", flush=True)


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
        "--analysis-seed", type=int, help="Default: source split seed."
    )
    parser.add_argument("--n-init", type=int, default=DEFAULT_N_INIT)
    parser.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER)
    parser.add_argument(
        "--plot-samples",
        type=int,
        default=DEFAULT_PLOT_SAMPLES,
        help="Maximum validation images for each qualitative projection.",
    )
    parser.add_argument(
        "--projections", choices=PROJECTION_CHOICES, default="both"
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Score fitted centers on the held-out test split.",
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
