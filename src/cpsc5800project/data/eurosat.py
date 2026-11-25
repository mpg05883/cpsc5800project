"""EuroSAT RGB with reproducible stratified train/validation/test splits."""

from pathlib import Path

from cpsc5800project.data.image_classification import (
    DatasetSplits,
    ImageClassificationDataset,
    ImageTransform,
)
from cpsc5800project.data.splits import stratified_split_indices
from cpsc5800project.utils.path import resolve_data_dir


def load_eurosat(
    root: str | Path | None = None,
    *,
    seed: int = 42,
    download: bool = False,
    train_transform: ImageTransform | None = None,
    eval_transform: ImageTransform | None = None,
) -> DatasetSplits:
    """Load native 64x64 EuroSAT RGB images in an 80/10/10 split.

    Args:
        root: Parent data directory. Defaults to the repo-root ``data/``.
            Torchvision stores images under ``root/eurosat/2750/``.
        seed: Seed for the per-class split shuffle and label sampling.
        download: Explicitly allow torchvision to download missing images.
            The default reads existing files without creating directories.
        train_transform: Optional transform for training images.
        eval_transform: Optional transform for validation and test images.

    Returns:
        Training, validation, and test views. Adaptation and labeled
        subsets are available through the returned object's methods.
    """
    try:
        from torchvision.datasets import EuroSAT
    except ModuleNotFoundError as exc:
        if exc.name != "torchvision":
            raise
        raise RuntimeError(
            "EuroSAT requires torchvision. "
            "Install the dataset packages with 'uv add torchvision medmnist'."
        ) from exc

    data_root = resolve_data_dir() if root is None else Path(root).expanduser()
    source = EuroSAT(root=data_root, download=download)
    indices = stratified_split_indices(source.targets, seed=seed)
    views = {
        split: ImageClassificationDataset(
            source,
            selected,
            source.targets,
            source.classes,
            train_transform if split == "train" else eval_transform,
        )
        for split, selected in indices.items()
    }
    return DatasetSplits(**views, seed=seed)
