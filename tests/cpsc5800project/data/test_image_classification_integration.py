"""Test dataset boundaries with small local images and official loaders."""

from collections import Counter

import numpy as np
import pytest
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor

from cpsc5800project.data.__main__ import main
from cpsc5800project.data.eurosat import load_eurosat
from cpsc5800project.data.pathmnist import load_pathmnist


@pytest.fixture
def eurosat_root(tmp_path):
    for class_name in ("AnnualCrop", "Forest"):
        directory = tmp_path / "eurosat" / "2750" / class_name
        directory.mkdir(parents=True)
        for index in range(125):
            image = Image.new("RGB", (64, 64), (index, 20, 30))
            image.save(directory / f"{class_name}_{index:03d}.jpg")
    return tmp_path


@pytest.fixture
def pathmnist_root(tmp_path, monkeypatch):
    medmnist = pytest.importorskip("medmnist")
    counts = {"train": 200, "val": 3, "test": 4}
    monkeypatch.setitem(medmnist.INFO["pathmnist"], "n_samples", counts)
    arrays = {}
    for split, value in (("train", 17), ("val", 83), ("test", 151)):
        count = counts[split]
        arrays[f"{split}_images"] = np.full(
            (count, 64, 64, 3), value, dtype=np.uint8
        )
        arrays[f"{split}_labels"] = np.array(
            [[index % 2] for index in range(count)], dtype=np.uint8
        )
    directory = tmp_path / "pathmnist"
    directory.mkdir()
    np.savez(directory / "pathmnist_64.npz", **arrays)
    return tmp_path


class TestEuroSAT:
    def test_stratifies_disjoint_partitions(self, eurosat_root):
        splits = load_eurosat(eurosat_root)
        assert [len(splits.train), len(splits.val), len(splits.test)] == [
            200,
            24,
            26,
        ]
        partitions = (splits.train, splits.val, splits.test)
        indices = [set(split.indices) for split in partitions]
        assert not indices[0] & indices[1]
        assert not indices[0] & indices[2]
        assert not indices[1] & indices[2]
        assert set.union(*indices) == set(range(250))
        assert Counter(splits.train.targets) == {0: 100, 1: 100}
        assert Counter(splits.val.targets) == {0: 12, 1: 12}
        assert Counter(splits.test.targets) == {0: 13, 1: 13}

    def test_reuses_seed_and_changes_membership_with_another_seed(
        self, eurosat_root
    ):
        first = load_eurosat(eurosat_root, seed=42)
        repeat = load_eurosat(eurosat_root, seed=42)
        other = load_eurosat(eurosat_root, seed=43)
        assert first.train.indices == repeat.train.indices
        assert first.val.indices == repeat.val.indices
        assert first.test.indices == repeat.test.indices
        assert first.train.indices != other.train.indices

    def test_returns_native_rgb_and_integer_labels(self, eurosat_root):
        splits = load_eurosat(eurosat_root)
        for split in (splits.train, splits.val, splits.test):
            image, target = split[0]
            assert image.mode == "RGB"
            assert image.size == (64, 64)
            assert isinstance(target, int)
        assert tuple(splits.train.classes) == ("AnnualCrop", "Forest")

    @pytest.mark.parametrize("fraction", [0.01, 0.1])
    def test_limits_labels_only_within_training(self, eurosat_root, fraction):
        splits = load_eurosat(eurosat_root)
        labeled = splits.labeled_train(fraction)
        assert len(labeled) == round(200 * fraction)
        assert set(labeled.indices) <= set(splits.train.indices)
        assert not set(labeled.indices) & set(splits.val.indices)
        assert not set(labeled.indices) & set(splits.test.indices)
        assert set(labeled.targets) == {0, 1}
        assert len(splits.adaptation()) == 200
        assert len(splits.val) == 24
        assert len(splits.test) == 26

    def test_adaptation_returns_training_images_without_labels(
        self, eurosat_root
    ):
        splits = load_eurosat(eurosat_root)
        adaptation = splits.adaptation()
        assert adaptation.indices == splits.train.indices
        assert not hasattr(adaptation, "targets")
        assert isinstance(adaptation[0], Image.Image)
        assert adaptation[0].tobytes() == splits.train[0][0].tobytes()

    def test_assigns_transforms_to_the_correct_views(self, eurosat_root):
        splits = load_eurosat(
            eurosat_root,
            train_transform=lambda image: ("training", image.size),
            eval_transform=lambda image: ("evaluation", image.mode),
        )
        assert splits.train[0][0] == ("training", (64, 64))
        assert splits.val[0][0] == ("evaluation", "RGB")
        assert splits.test[0][0] == ("evaluation", "RGB")
        assert splits.adaptation()[0] == ("training", (64, 64))
        assert splits.labeled_train(0.01)[0][0] == ("training", (64, 64))
        adaptation = splits.adaptation(transform=lambda image: image.mode)
        assert adaptation[0] == "RGB"
        labeled = splits.labeled_train(
            0.01, transform=lambda image: image.mode
        )
        assert labeled[0][0] == "RGB"

    def test_does_not_create_or_download_missing_data(self, tmp_path):
        root = tmp_path / "absent"
        with pytest.raises((FileNotFoundError, RuntimeError)):
            load_eurosat(root)
        assert not root.exists()

    def test_download_requires_explicit_opt_in(
        self, eurosat_root, monkeypatch
    ):
        from torchvision.datasets import EuroSAT

        calls = []
        monkeypatch.setattr(
            EuroSAT, "download", lambda dataset: calls.append(dataset.root)
        )
        load_eurosat(eurosat_root)
        assert calls == []
        load_eurosat(eurosat_root, download=True)
        assert calls == [str(eurosat_root)]

    def test_batches_images_and_scalar_class_targets(self, eurosat_root):
        splits = load_eurosat(eurosat_root, train_transform=ToTensor())
        images, targets = next(iter(DataLoader(splits.train, batch_size=4)))
        assert images.shape == (4, 3, 64, 64)
        assert targets.shape == (4,)
        adaptation = DataLoader(splits.adaptation(), batch_size=4)
        assert next(iter(adaptation)).shape == (4, 3, 64, 64)

    def test_rejects_an_image_with_the_wrong_native_size(self, eurosat_root):
        splits = load_eurosat(eurosat_root)
        paths = sorted((eurosat_root / "eurosat" / "2750").rglob("*.jpg"))
        Image.new("RGB", (32, 32)).save(paths[splits.train.indices[0]])
        with pytest.raises(ValueError, match="64"):
            splits.train[0]

    def test_inspection_command_reports_split_and_label_counts(
        self, eurosat_root, capsys
    ):
        main(["--dataset", "eurosat", "--data-root", str(eurosat_root)])
        assert capsys.readouterr().out == (
            "eurosat: classes=2 image=64x64 RGB seed=42\n"
            "  train=200 val=24 test=26\n"
            "  adaptation=200 labeled_1pct=2 labeled_10pct=20\n"
        )

    def test_inspection_command_exits_without_creating_missing_data(
        self, tmp_path, capsys
    ):
        root = tmp_path / "absent"
        with pytest.raises(SystemExit) as exc:
            main(["--dataset", "eurosat", "--data-root", str(root)])
        assert exc.value.code == 2
        assert "Dataset not found" in capsys.readouterr().err
        assert not root.exists()


class TestPathMNIST:
    def test_preserves_official_partition_membership(self, pathmnist_root):
        splits = load_pathmnist(pathmnist_root)
        assert [len(splits.train), len(splits.val), len(splits.test)] == [
            200,
            3,
            4,
        ]
        partitions = ((splits.train, 17), (splits.val, 83), (splits.test, 151))
        for split, value in partitions:
            image, target = split[0]
            assert image.getpixel((0, 0)) == (value, value, value)
            assert image.mode == "RGB"
            assert image.size == (64, 64)
            assert isinstance(target, int)
        assert len(splits.train.classes) == 9

    @pytest.mark.parametrize("fraction", [0.01, 0.1])
    def test_uses_all_training_images_before_label_restriction(
        self, pathmnist_root, fraction
    ):
        splits = load_pathmnist(pathmnist_root)
        adaptation = splits.adaptation()
        labeled = splits.labeled_train(fraction)
        assert len(adaptation) == 200
        assert len(labeled) == round(200 * fraction)
        assert set(labeled.indices) <= set(splits.train.indices)
        assert set(labeled.targets) == {0, 1}
        assert adaptation[0].getpixel((0, 0)) == (17, 17, 17)
        assert labeled[0][0].getpixel((0, 0)) == (17, 17, 17)
        assert not hasattr(adaptation, "targets")
        assert len(splits.val) == 3
        assert len(splits.test) == 4

    def test_labeled_subset_is_reproducible(self, pathmnist_root):
        splits = load_pathmnist(pathmnist_root, seed=42)
        first = splits.labeled_train(0.1)
        repeat = splits.labeled_train(0.1, seed=42)
        other = splits.labeled_train(0.1, seed=43)
        assert first.indices == repeat.indices
        assert first.indices != other.indices

    def test_transforms_preserve_integer_targets(self, pathmnist_root):
        splits = load_pathmnist(
            pathmnist_root,
            train_transform=lambda image: ("training", image.size),
            eval_transform=lambda image: ("evaluation", image.mode),
        )
        image, target = splits.train[0]
        assert image == ("training", (64, 64))
        assert isinstance(target, int)
        assert splits.val[0][0] == ("evaluation", "RGB")
        assert splits.test[0][0] == ("evaluation", "RGB")
        assert splits.adaptation()[0] == ("training", (64, 64))

    def test_does_not_create_or_download_missing_data(self, tmp_path):
        pytest.importorskip("medmnist")
        root = tmp_path / "absent"
        with pytest.raises((FileNotFoundError, RuntimeError)):
            load_pathmnist(root)
        assert not root.exists()

    def test_download_requires_explicit_opt_in(
        self, pathmnist_root, monkeypatch
    ):
        from medmnist import PathMNIST

        calls = []
        monkeypatch.setattr(
            PathMNIST, "download", lambda dataset: calls.append(dataset.root)
        )
        load_pathmnist(pathmnist_root)
        assert calls == []
        load_pathmnist(pathmnist_root, download=True)
        assert calls == [str(pathmnist_root / "pathmnist")]
