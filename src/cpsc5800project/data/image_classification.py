"""Training views shared by the RGB classification datasets."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from PIL import Image
from torch.utils.data import Dataset

from cpsc5800project.data.splits import stratified_subset_indices

ImageTransform = Callable[[Image.Image], Any]
IMAGE_SIZE = (64, 64)


def _load_image(source: Dataset, index: int) -> Image.Image:
    """Read a native 64-pixel image without changing its resolution."""
    image, _ = source[index]
    if image.size != IMAGE_SIZE:
        raise ValueError(
            f"Expected a 64x64 image, got {image.size!r} at index {index}."
        )
    return image.convert("RGB")


class ImageClassificationDataset(Dataset):
    """A labeled split with source indices and scalar class targets.

    The source must return untransformed PIL images. The view applies its
    own transform after checking the native image resolution and mode.
    """

    def __init__(
        self,
        source: Dataset,
        indices: Sequence[int],
        targets: Sequence[int],
        classes: Sequence[str],
        transform: ImageTransform | None = None,
    ) -> None:
        self._source = source
        self._source_targets = targets
        self.indices = list(indices)
        self.targets = [int(targets[index]) for index in self.indices]
        self.classes = tuple(classes)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        image = _load_image(self._source, self.indices[index])
        if self.transform is not None:
            image = self.transform(image)
        return image, self.targets[index]


class UnlabeledImageDataset(Dataset):
    """A training-only view that returns images without class targets."""

    def __init__(
        self,
        source: Dataset,
        indices: Sequence[int],
        transform: ImageTransform | None = None,
    ) -> None:
        self._source = source
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> Any:
        image = _load_image(self._source, self.indices[index])
        if self.transform is not None:
            image = self.transform(image)
        return image


@dataclass(frozen=True)
class DatasetSplits:
    """Separate adaptation, labeled-training, and evaluation data views."""

    train: ImageClassificationDataset
    val: ImageClassificationDataset
    test: ImageClassificationDataset
    seed: int = 42

    @property
    def classes(self) -> tuple[str, ...]:
        """Return class names in class-ID order."""
        return self.train.classes

    def adaptation(
        self, transform: ImageTransform | None = None
    ) -> UnlabeledImageDataset:
        """Use every training image without labels for adaptation.

        A supplied transform replaces the training transform. Otherwise,
        this view inherits the training transform.
        """
        return UnlabeledImageDataset(
            self.train._source,
            self.train.indices,
            self.train.transform if transform is None else transform,
        )

    def labeled_train(
        self,
        fraction: float,
        seed: int | None = None,
        transform: ImageTransform | None = None,
    ) -> ImageClassificationDataset:
        """Select a stratified fraction of training labels only.

        Use 0.01 or 0.10 for the project's label-scarcity settings. The
        default sampling seed matches the split seed. A supplied transform
        replaces the training transform; otherwise it is inherited.
        """
        selected = stratified_subset_indices(
            self.train.targets,
            fraction,
            seed=self.seed if seed is None else seed,
        )
        return ImageClassificationDataset(
            self.train._source,
            [self.train.indices[index] for index in selected],
            self.train._source_targets,
            self.train.classes,
            self.train.transform if transform is None else transform,
        )
