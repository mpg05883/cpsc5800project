"""Randomized property checks for the SSCL ablation switches."""

import argparse
import random
import runpy
from pathlib import Path

import pytest
from torchvision import transforms

from cpsc5800project.data import contrastive
from cpsc5800project.utils.path import resolve_root_dir

RUN = (
    resolve_root_dir() / "experiments" / "2026-11-25_resnet50-sscl" / "run.py"
)
JITTER_NAMES = {"default", "no-blur"}
BLUR_NAMES = {"default", "no-jitter"}


def _steps(name):
    return contrastive.training_augmentation(name).transforms


@pytest.mark.parametrize("name", contrastive.AUGMENTATIONS)
def test_pipeline_structure_matches_name(name):
    steps = _steps(name)
    kinds = [type(s.transforms[0]) for s in steps if hasattr(s, "transforms")]
    assert isinstance(steps[0], transforms.RandomResizedCrop)
    assert (transforms.ColorJitter in kinds) == (name in JITTER_NAMES)
    assert (transforms.GaussianBlur in kinds) == (name in BLUR_NAMES)


def test_default_is_the_default_name():
    first = _steps("default")
    second = contrastive.training_augmentation().transforms
    assert [repr(s) for s in first] == [repr(s) for s in second]


def test_random_names_are_rejected_unless_known():
    rng = random.Random(0)
    alphabet = "abcdefghijklmnopqrstuvwxyz-_ "
    for _ in range(300):
        name = "".join(rng.choices(alphabet, k=rng.randint(0, 12)))
        if name in contrastive.AUGMENTATIONS:
            continue
        with pytest.raises(ValueError):
            contrastive.training_augmentation(name)


def _args(rng):
    return argparse.Namespace(
        dataset=rng.choice(["eurosat", "pathmnist"]),
        seed=rng.choice([42, 43]),
        batch_size=rng.choice([32, 64]),
        epochs=rng.choice([5, 10, 20]),
        lr=rng.choice([1e-4, 1e-3]),
        temperature=rng.choice([0.1, 0.2, 0.5]),
        augmentation=rng.choice(contrastive.AUGMENTATIONS),
        weights=rng.choice(["v1", "v2"]),
        limit_images=rng.choice([None, 10]),
        output_dir=Path("results/sscl/run"),
        checkpoint_dir=Path("ckpt"),
    )


def test_checkpoint_names_are_injective_in_ablation_settings():
    module = runpy.run_path(str(RUN))
    paths = module["_checkpoint_paths"]
    rng = random.Random(1)
    seen = {}
    for _ in range(500):
        args = _args(rng)
        key = tuple(sorted((k, str(v)) for k, v in vars(args).items()))
        path = paths(args)["sscl"]
        assert seen.setdefault(path, key) == key
        if args.augmentation == "default" and args.weights == "v2":
            assert "aug-" not in path.name
            assert "weights-" not in path.name
