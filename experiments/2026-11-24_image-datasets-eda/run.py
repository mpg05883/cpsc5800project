"""Check the released image datasets and write CPU-only EDA results."""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from cpsc5800project.data.eda import write_dataset_eda
from cpsc5800project.data.eurosat import load_eurosat
from cpsc5800project.data.image_classification import DatasetSplits
from cpsc5800project.data.pathmnist import load_pathmnist
from cpsc5800project.utils.path import resolve_data_dir, resolve_root_dir

EXPERIMENT = "2026-11-24_image-datasets-eda"
EXPECTED = {
    "eurosat": (21600, 2700, 2700, 10),
    "pathmnist": (89996, 10004, 7180, 9),
}


def _check_release(name: str, splits: DatasetSplits) -> None:
    expected = EXPECTED[name]
    observed = (
        len(splits.train),
        len(splits.val),
        len(splits.test),
        len(splits.classes),
    )
    if observed != expected:
        raise ValueError(
            f"{name}: expected train/val/test/classes {expected}, "
            f"observed {observed}. Check the dataset files."
        )


def _publish_results(args: argparse.Namespace, path: Path) -> None:
    """Publish an artifact only for an explicitly tracked run."""
    if args.wandb_mode != "online":
        return
    import wandb

    from cpsc5800project.utils.wandb import create_slurm_config, init_run

    config = argparse.Namespace(
        **{
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        }
    )
    run = init_run(
        config,
        job_type="eda",
        name=path.name,
        group=EXPERIMENT,
        config=create_slurm_config(),
    )
    artifact = wandb.Artifact(f"image-eda-{run.id}", type="eda-results")
    artifact.add_dir(str(path))
    run.log_artifact(artifact)
    run.finish()


def main() -> None:
    """Generate local results, with W&B disabled by default."""
    run_id = os.environ.get("SLURM_JOB_ID") or datetime.now(
        timezone.utc
    ).strftime("local-%Y%m%d-%H%M%S-%f")
    default_output = (
        resolve_root_dir() / "experiments" / EXPERIMENT / "results" / run_id
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", choices=("all", "eurosat", "pathmnist"), default="all"
    )
    parser.add_argument("--data-root", type=Path, default=resolve_data_dir())
    parser.add_argument("--output-dir", type=Path, default=default_output)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples-per-class", type=int, default=4)
    parser.add_argument("--pixel-samples", type=int, default=1000)
    parser.add_argument(
        "--wandb-mode", choices=("disabled", "online"), default="disabled"
    )
    args = parser.parse_args()
    loaders = {"eurosat": load_eurosat, "pathmnist": load_pathmnist}
    names = tuple(loaders) if args.dataset == "all" else (args.dataset,)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summaries = {}
    for name in names:
        print(f"Loading {name}", flush=True)
        splits = loaders[name](root=args.data_root, seed=args.seed)
        _check_release(name, splits)
        summaries[name] = write_dataset_eda(
            name,
            splits,
            args.output_dir / name,
            seed=args.seed,
            samples_per_class=args.samples_per_class,
            pixel_sample_count=args.pixel_samples,
        )
        print(summaries[name]["counts"], flush=True)
        del splits
    (args.output_dir / "summary.json").write_text(
        json.dumps(summaries, indent=2) + "\n"
    )
    _publish_results(args, args.output_dir)
    print(f"EDA complete: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
