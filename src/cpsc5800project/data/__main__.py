"""Download or inspect the local EuroSAT RGB and PathMNIST datasets."""

import argparse
import importlib
from pathlib import Path

from cpsc5800project.utils.path import resolve_data_dir


def main(argv: list[str] | None = None) -> None:
    """Print split sizes and label budgets without starting training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("eurosat", "pathmnist", "all"),
        default="all",
        help="Dataset to inspect (default: all).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=resolve_data_dir(),
        help="Parent directory for eurosat/ and pathmnist/.",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Split and label sampling seed."
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Explicitly allow downloads into the data directory.",
    )
    args = parser.parse_args(argv)
    names = (
        ("eurosat", "pathmnist")
        if args.dataset == "all"
        else (args.dataset,)
    )
    for name in names:
        try:
            module = importlib.import_module(f"cpsc5800project.data.{name}")
            load = getattr(module, f"load_{name}")
            splits = load(
                root=args.data_root,
                seed=args.seed,
                download=args.download,
            )
            for split in (splits.train, splits.val, splits.test):
                split[0]
            one_percent = len(splits.labeled_train(0.01))
            ten_percent = len(splits.labeled_train(0.1))
        except ImportError as exc:
            parser.exit(
                2,
                f"{name}: {exc}\n"
                "Complete the local dataset setup in README.md: "
                "uv add 'torchvision>=0.21' 'medmnist>=3.0'\n",
            )
        except (OSError, RuntimeError, ValueError) as exc:
            parser.exit(2, f"{name}: {exc}\n")
        print(
            f"{name}: classes={len(splits.classes)} "
            f"image=64x64 RGB seed={args.seed}"
        )
        print(
            f"  train={len(splits.train)} val={len(splits.val)} "
            f"test={len(splits.test)}"
        )
        print(
            f"  adaptation={len(splits.adaptation())} "
            f"labeled_1pct={one_percent} labeled_10pct={ten_percent}"
        )


if __name__ == "__main__":
    main()
