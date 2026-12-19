"""Embed one dataset with an SSCL encoder adapted on another dataset.

The output folder has the layout of a ResNet-50 SSCL run, so the
2026-12-03 probe script reads it unchanged with ``--embedding-dir``.
"""

import argparse
import json
import subprocess
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cpsc5800project.data.eurosat import load_eurosat
from cpsc5800project.data.image_classification import DatasetSplits
from cpsc5800project.data.pathmnist import load_pathmnist
from cpsc5800project.models.embeddings import extract_frozen_embeddings
from cpsc5800project.models.resnet50 import (
    ENCODER_DIM,
    IMAGENET_WEIGHTS,
    initialize_encoders,
)
from cpsc5800project.utils.path import resolve_data_dir, resolve_root_dir

EXPERIMENT = "2026-12-19_cross-domain-transfer"
# The probe script accepts only configs that name the SSCL experiment.
SOURCE_EXPERIMENT = "2026-11-25_resnet50-sscl"
DATASETS = ("eurosat", "pathmnist")
# Checkpoint names hold the SSCL settings (see _checkpoint_paths in
# 2026-11-25_resnet50-sscl/run.py). Only default-setting runs match.
CHECKPOINT_PATTERN = (
    "sscl_encoder_resnet50_{dataset}_seed{seed}"
    "_bs32_ep20_lr0.0001_temp0.2_*.pt"
)


def find_checkpoint(
    directories: list[Path], dataset: str, seed: int
) -> Path:
    """Return the one SSCL encoder checkpoint of a dataset and seed."""
    pattern = CHECKPOINT_PATTERN.format(dataset=dataset, seed=seed)
    matches = sorted(
        path for folder in directories for path in folder.glob(pattern)
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one checkpoint matching {pattern} in "
            f"{[str(folder) for folder in directories]}, "
            f"found {len(matches)}."
        )
    return matches[0]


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


def save_embeddings(
    splits: DatasetSplits,
    baseline: torch.nn.Module,
    adapted: torch.nn.Module,
    output_dir: Path,
    *,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> dict[str, int]:
    """Save paired features and source indices in fixed partition order."""
    counts = {}
    for name in ("train", "val", "test"):
        split = getattr(splits, name)
        loader = DataLoader(
            split,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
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
                    split.indices, dtype=torch.long
                ),
            },
            output_dir / f"{name}_embeddings.pt",
        )
        counts[name] = len(split)
        print(
            f"{name}: {len(split)} x {ENCODER_DIM} features per encoder",
            flush=True,
        )
        del features
    return counts


def run(args: argparse.Namespace) -> None:
    """Load the source encoder and embed the target dataset."""
    if args.source_dataset == args.target_dataset:
        raise ValueError("Source and target dataset must differ.")
    if args.output_dir.resolve().is_relative_to(resolve_data_dir().resolve()):
        raise ValueError("Outputs must not be in the data directory.")
    checkpoint = find_checkpoint(
        args.checkpoint_dir, args.source_dataset, args.seed
    )
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    baseline, adapted = initialize_encoders()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    adapted.load_state_dict(state)
    if all(
        torch.equal(value, state[key])
        for key, value in baseline.state_dict().items()
    ):
        raise ValueError(f"{checkpoint} equals the ImageNet encoder.")
    adapted.requires_grad_(False).eval()

    preprocessing = IMAGENET_WEIGHTS.transforms()
    loaders = {"eurosat": load_eurosat, "pathmnist": load_pathmnist}
    splits = loaders[args.target_dataset](
        root=args.data_root,
        seed=args.split_seed,
        download=False,
        train_transform=preprocessing,
        eval_transform=preprocessing,
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "experiment": SOURCE_EXPERIMENT,
        "transfer_experiment": EXPERIMENT,
        "dataset": args.target_dataset,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "limit_images": None,
        "encoder_source_dataset": args.source_dataset,
        "encoder_source_seed": args.seed,
        "encoder_checkpoint": checkpoint.name,
        "weights": IMAGENET_WEIGHTS.name,
        "device": str(device),
        **_git_config(),
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2) + "\n"
    )
    counts = save_embeddings(
        splits,
        baseline,
        adapted,
        args.output_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(
            {"embedding_counts": counts, "embedding_dim": ENCODER_DIM},
            indent=2,
        )
        + "\n"
    )
    print(f"Embeddings complete: {args.output_dir}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dataset", choices=DATASETS, required=True)
    parser.add_argument("--target-dataset", choices=DATASETS, required=True)
    parser.add_argument(
        "--seed",
        type=int,
        required=True,
        help="SSCL training seed of the source encoder.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        nargs="+",
        required=True,
        help="Folders searched for the source SSCL encoder checkpoint.",
    )
    parser.add_argument("--data-root", type=Path, default=resolve_data_dir())
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New directory."
    )
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
