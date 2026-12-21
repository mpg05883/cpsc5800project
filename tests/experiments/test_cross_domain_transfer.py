"""Tests for the cross-domain transfer embedding script."""

import importlib.util
from pathlib import Path

import pytest

PATH = (
    Path(__file__).resolve().parents[2]
    / "experiments/2026-12-19_cross-domain-transfer/extract_embeddings.py"
)


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("extract_embeddings", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _touch(folder: Path, dataset: str, seed: int, run: str) -> Path:
    name = (
        f"sscl_encoder_resnet50_{dataset}_seed{seed}"
        f"_bs32_ep20_lr0.0001_temp0.2_{run}.pt"
    )
    path = folder / name
    path.touch()
    return path


def test_find_checkpoint_matches_dataset_and_seed(mod, tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    wanted = _touch(old, "eurosat", 42, "34779582")
    _touch(old, "pathmnist", 42, "34799950")
    _touch(new, "eurosat", 43, "seed43")
    assert mod.find_checkpoint([old, new], "eurosat", 42) == wanted


def test_find_checkpoint_seed_is_not_a_prefix(mod, tmp_path):
    _touch(tmp_path, "eurosat", 420, "x")
    with pytest.raises(FileNotFoundError):
        mod.find_checkpoint([tmp_path], "eurosat", 42)


def test_find_checkpoint_rejects_duplicates(mod, tmp_path):
    _touch(tmp_path, "eurosat", 42, "a")
    _touch(tmp_path, "eurosat", 42, "b")
    with pytest.raises(FileNotFoundError, match="found 2"):
        mod.find_checkpoint([tmp_path], "eurosat", 42)
