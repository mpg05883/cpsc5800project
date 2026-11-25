"""PathMNIST at native 64x64 resolution with its official partitions."""

from pathlib import Path

from cpsc5800project.data.image_classification import (
    DatasetSplits,
    ImageClassificationDataset,
    ImageTransform,
)
from cpsc5800project.utils.path import resolve_data_dir


def load_pathmnist(
    root: str | Path | None = None,
    *,
    seed: int = 42,
    download: bool = False,
    train_transform: ImageTransform | None = None,
    eval_transform: ImageTransform | None = None,
) -> DatasetSplits:
    """Load the official 64x64 RGB PathMNIST train/val/test partitions.

    Args:
        root: Parent data directory. Defaults to the repo-root ``data/``.
            MedMNIST reads ``root/pathmnist/pathmnist_64.npz``.
        seed: Seed for labeled training subsets; official splits are fixed.
        download: Explicitly allow the official archive download. The
            default reads existing files without creating directories.
        train_transform: Optional transform for training images.
        eval_transform: Optional transform for validation and test images.

    Returns:
        The predefined training, validation, and test partitions. The
        training view returns scalar integer labels, matching EuroSAT.
    """
    try:
        from medmnist import PathMNIST
    except ModuleNotFoundError as exc:
        if exc.name != "medmnist":
            raise
        raise RuntimeError(
            "PathMNIST requires medmnist. "
            "Install the dataset packages with 'uv add torchvision medmnist'."
        ) from exc

    data_root = resolve_data_dir() if root is None else Path(root).expanduser()
    dataset_root = data_root / "pathmnist"
    if download:
        dataset_root.mkdir(parents=True, exist_ok=True)
    elif not dataset_root.is_dir():
        raise FileNotFoundError(
            f"PathMNIST directory not found: {dataset_root}. "
            "Use download=True to explicitly download the dataset."
        )

    views = {}
    for split in ("train", "val", "test"):
        source = PathMNIST(
            root=str(dataset_root),
            split=split,
            size=64,
            as_rgb=True,
            download=download and split == "train",
        )
        targets = [int(label.item()) for label in source.labels]
        classes = tuple(
            source.info["label"][str(index)]
            for index in range(len(source.info["label"]))
        )
        views[split] = ImageClassificationDataset(
            source,
            range(len(targets)),
            targets,
            classes,
            train_transform if split == "train" else eval_transform,
        )
    return DatasetSplits(**views, seed=seed)
