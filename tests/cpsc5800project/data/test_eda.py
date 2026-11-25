"""Check EDA summaries without accessing any released dataset files."""

import csv
from pathlib import Path

import pytest
from PIL import Image
from torch.utils.data import Dataset

from cpsc5800project.data.eda import write_dataset_eda
from cpsc5800project.data.image_classification import (
    DatasetSplits,
    ImageClassificationDataset,
)


class ConstantImages(Dataset):
    def __init__(self, count: int, allow_images: bool = True) -> None:
        self.count = count
        self.allow_images = allow_images

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> tuple[Image.Image, int]:
        if not self.allow_images:
            raise AssertionError("EDA accessed an evaluation image.")
        return Image.new("RGB", (64, 64), (10, 80, 200)), index % 2


def make_view(count: int, allow_images: bool) -> ImageClassificationDataset:
    source = ConstantImages(count, allow_images)
    return ImageClassificationDataset(
        source,
        range(count),
        [index % 2 for index in range(count)],
        ("Background", "Foreground"),
    )


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_eda_reports_counts_and_training_pixels_only(tmp_path):
    splits = DatasetSplits(
        train=make_view(200, True),
        val=make_view(10, False),
        test=make_view(12, False),
    )
    output = tmp_path / "eda"
    result = write_dataset_eda(
        "synthetic", splits, output, samples_per_class=2, pixel_sample_count=3
    )
    assert result["counts"] == {
        "train": 200,
        "val": 10,
        "test": 12,
        "labeled_1pct": 2,
        "labeled_10pct": 20,
        "adaptation": 200,
    }
    assert result["rgb_sample_count"] == 3
    rows = read_rows(output / "rgb_stats.csv")
    assert [row["channel"] for row in rows] == ["red", "green", "blue"]
    assert [float(row["mean"]) for row in rows] == pytest.approx(
        [10 / 255, 80 / 255, 200 / 255]
    )
    assert all(float(row["std"]) == pytest.approx(0.0) for row in rows)
    assert all(int(row["pixels"]) == 3 * 64 * 64 for row in rows)
    counts = read_rows(output / "class_counts.csv")
    train_counts = [
        int(row["count"]) for row in counts if row["split"] == "train"
    ]
    assert train_counts == [100, 100]
    samples = read_rows(output / "sample_images.csv")
    assert len(samples) == 4
    assert all(int(row["train_index"]) < 200 for row in samples)
    for filename in ("sample_images.png", "classes.png", "rgb_histogram.png"):
        with Image.open(output / filename) as image:
            image.verify()


def test_eda_preserves_existing_results(tmp_path):
    splits = DatasetSplits(
        train=make_view(200, True),
        val=make_view(10, False),
        test=make_view(10, False),
    )
    output = tmp_path / "results"
    output.mkdir()
    existing = output / "summary.csv"
    existing.write_text("previous results")
    with pytest.raises(FileExistsError):
        write_dataset_eda("synthetic", splits, output)
    assert existing.read_text() == "previous results"
