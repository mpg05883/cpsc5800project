"""Adapt a pretrained ResNet-50 and extract frozen image embeddings."""

import argparse
import csv
import json
import os
import random
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from cpsc5800project.data.contrastive import (
    AUGMENTATIONS,
    build_adaptation_loader,
)
from cpsc5800project.data.eurosat import load_eurosat
from cpsc5800project.data.image_classification import DatasetSplits
from cpsc5800project.data.pathmnist import load_pathmnist
from cpsc5800project.models.embeddings import extract_frozen_embeddings
from cpsc5800project.models.resnet50 import (
    ENCODER_DIM,
    ENCODER_WEIGHTS,
    build_projection_head,
    initialize_encoders,
)
from cpsc5800project.training.sscl import EpochMetrics, fine_tune_sscl
from cpsc5800project.utils.path import resolve_data_dir, resolve_root_dir

EXPERIMENT = "2026-11-25_resnet50-sscl"
BACKBONE = "resnet50"


def _device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    return torch.device(name)


def _git_config() -> dict:
    """Record whether the working tree can be reproduced from its commit."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=resolve_root_dir(),
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=resolve_root_dir(),
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return {"code_commit": None, "code_dirty": None}
    return {"code_commit": commit, "code_dirty": bool(status.strip())}


def _checkpoint_paths(args: argparse.Namespace) -> dict[str, Path]:
    """Name both encoder checkpoints after the run that produced them.

    The name holds the backbone, dataset, seed, batch size, epochs,
    learning rate, temperature and run ID, so files from different runs
    can share one folder.
    """
    parts = [
        BACKBONE,
        args.dataset,
        f"seed{args.seed}",
        f"bs{args.batch_size}",
        f"ep{args.epochs}",
        f"lr{args.lr:g}",
        f"temp{args.temperature:g}",
    ]
    if args.augmentation != "default":
        parts.append(f"aug-{args.augmentation}")
    if args.weights != "v2":
        parts.append(f"weights-{args.weights}")
    if args.limit_images is not None:
        parts.append(f"limit{args.limit_images}")
    parts.append(args.output_dir.name)
    suffix = "_".join(parts)
    return {
        role: args.checkpoint_dir / f"{role}_encoder_{suffix}.pt"
        for role in ("baseline", "sscl")
    }


def _log_checkpoints(
    run, paths: dict[str, Path], args: argparse.Namespace
) -> None:
    """Upload both checkpoint files to W&B as one model artifact."""
    import wandb

    name = paths["sscl"].stem.removeprefix("sscl_encoder_")
    artifact = wandb.Artifact(
        name=f"{BACKBONE}-sscl-{name}".replace("_", "-"),
        type="model",
        metadata={
            "backbone": BACKBONE,
            "dataset": args.dataset,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "lr": args.lr,
            "temperature": args.temperature,
            "augmentation": args.augmentation,
            "weights": args.weights,
        },
    )
    for path in paths.values():
        artifact.add_file(str(path))
    run.log_artifact(artifact)


def _save_checkpoint(encoder: nn.Module, path: Path) -> None:
    state = {
        key: tensor.detach().cpu()
        for key, tensor in encoder.state_dict().items()
    }
    torch.save(state, path)


def _save_embeddings(
    splits: DatasetSplits,
    baseline: nn.Module,
    adapted: nn.Module,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, int]:
    """Save paired features and source indices in fixed partition order."""
    counts = {}
    for name in ("train", "val", "test"):
        split = getattr(splits, name)
        count = len(split)
        if args.limit_images is not None:
            count = min(count, args.limit_images)
        dataset = Subset(split, range(count))
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
        features = extract_frozen_embeddings(
            baseline, adapted, loader, device=device
        )
        torch.save(
            {
                "baseline": features.baseline,
                "sscl": features.sscl,
                "source_indices": torch.tensor(
                    split.indices[:count], dtype=torch.long
                ),
            },
            args.output_dir / f"{name}_embeddings.pt",
        )
        print(
            f"{name}: {count} x {ENCODER_DIM} features per encoder", flush=True
        )
        counts[name] = count
        del features
    return counts


def run_experiment(args: argparse.Namespace) -> None:
    """Train on the unlabeled partition and save encoder-only results."""
    device = _device(args.device)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    weights = ENCODER_WEIGHTS[args.weights]
    preprocessing = weights.transforms()
    loaders = {"eurosat": load_eurosat, "pathmnist": load_pathmnist}
    splits = loaders[args.dataset](
        root=args.data_root,
        seed=args.split_seed,
        download=False,
        train_transform=preprocessing,
        eval_transform=preprocessing,
    )
    loader = build_adaptation_loader(
        splits,
        batch_size=args.batch_size,
        seed=args.seed,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        limit_images=args.limit_images,
        augmentation=args.augmentation,
    )
    checkpoint_paths = _checkpoint_paths(args)
    for path in checkpoint_paths.values():
        if path.exists():
            raise FileExistsError(f"Checkpoint already exists: {path}")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    baseline, adapted = initialize_encoders(weights)
    projection_head = build_projection_head()
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(
        experiment=EXPERIMENT,
        device=str(device),
        weights=weights.name,
        encoder_parameters=sum(p.numel() for p in baseline.parameters()),
        projection_parameters=sum(
            p.numel() for p in projection_head.parameters()
        ),
        adaptation_images=len(loader.dataset),
        **_git_config(),
    )
    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2) + "\n"
    )

    run = None
    if args.real:
        from cpsc5800project.utils.wandb import create_slurm_config, init_run

        os.environ["WANDB_MODE"] = "online"
        run = init_run(
            argparse.Namespace(**config, wandb_mode="online"),
            job_type="training",
            name=f"{args.dataset}-{args.output_dir.name}",
            group=args.wandb_group,
            config=create_slurm_config(),
        )

    try:
        with (args.output_dir / "losses.csv").open("x", newline="") as file:
            writer = csv.DictWriter(
                file, fieldnames=["epoch", "loss", "images", "batches"]
            )
            writer.writeheader()

            def log_epoch(metrics: EpochMetrics) -> None:
                row = asdict(metrics)
                writer.writerow(row)
                file.flush()
                print(
                    f"Epoch {metrics.epoch}/{args.epochs}: "
                    f"loss={metrics.loss:.6f}, images={metrics.images}",
                    flush=True,
                )
                if run is not None:
                    run.log(row)

            history = fine_tune_sscl(
                adapted,
                projection_head,
                loader,
                device=device,
                epochs=args.epochs,
                learning_rate=args.lr,
                temperature=args.temperature,
                on_epoch=log_epoch,
            )

        del projection_head
        adapted.zero_grad(set_to_none=True)
        adapted.requires_grad_(False).eval()
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        _save_checkpoint(baseline, checkpoint_paths["baseline"])
        _save_checkpoint(adapted, checkpoint_paths["sscl"])
        counts = _save_embeddings(splits, baseline, adapted, args, device)
        summary = {
            "epochs": len(history),
            "final_loss": history[-1].loss,
            "embedding_counts": counts,
            "embedding_dim": ENCODER_DIM,
        }
        (args.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        if run is not None:
            run.log(summary)
            _log_checkpoints(run, checkpoint_paths, args)
    except BaseException:
        if run is not None:
            run.finish(exit_code=1)
        raise
    else:
        if run is not None:
            run.finish()
    print(f"SSCL complete: {args.output_dir}", flush=True)


def main(argv: list[str] | None = None) -> None:
    """Run one dataset with tracking disabled unless --real is supplied."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", choices=("eurosat", "pathmnist"), required=True
    )
    parser.add_argument("--data-root", type=Path, default=resolve_data_dir())
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="Default: experiments/<experiment>/results/checkpoints.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split-seed",
        type=int,
        help="Dataset split seed (default: --seed).",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument(
        "--augmentation",
        choices=AUGMENTATIONS,
        default="default",
        help="SSCL augmentation pipeline (ablation; default: main pipeline).",
    )
    parser.add_argument(
        "--weights",
        choices=tuple(ENCODER_WEIGHTS),
        default="v2",
        help="ImageNet checkpoint: v2 (main) or v1 (ablation).",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    parser.add_argument(
        "--limit-images",
        type=int,
        help="Development only: limit images in each partition.",
    )
    parser.add_argument(
        "--wandb-group",
        default=EXPERIMENT,
        help="W&B run group (default: this experiment's name).",
    )
    parser.add_argument("--real", action="store_true")
    args = parser.parse_args(argv)
    if args.split_seed is None:
        args.split_seed = args.seed
    if args.output_dir is None:
        run_id = os.environ.get("SLURM_JOB_ID") or datetime.now(
            timezone.utc
        ).strftime("local-%Y%m%d-%H%M%S-%f")
        args.output_dir = (
            resolve_root_dir()
            / "experiments"
            / EXPERIMENT
            / "results"
            / args.dataset
            / run_id
        )
    if args.checkpoint_dir is None:
        args.checkpoint_dir = (
            resolve_root_dir()
            / "experiments"
            / EXPERIMENT
            / "results"
            / "checkpoints"
        )
    run_experiment(args)


if __name__ == "__main__":
    main()
