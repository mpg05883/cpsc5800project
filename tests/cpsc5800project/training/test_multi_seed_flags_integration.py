"""Check the split-seed and W&B group flags of the five runners."""

import importlib
import json
import runpy

import pytest
import torch
from helpers.probe_data import synthetic_splits, write_embeddings

from cpsc5800project.data.eurosat import load_eurosat
from cpsc5800project.utils import wandb as wandb_utils
from cpsc5800project.utils.path import resolve_root_dir

SOURCE_EXPERIMENT = "2026-11-25_resnet50-sscl"
DOWNSTREAM = (
    "2026-12-01_linear-probe",
    "2026-12-01_knn-probe",
    "2026-12-01_embedding-organization",
    "2026-12-03_probe-full-labels",
)


class _TrackingStarted(Exception):
    """Stop a runner at init_run, before it fits or contacts W&B."""

    def __init__(self, group):
        super().__init__(group)
        self.group = group


def _stop_at_tracking(monkeypatch):
    def init_run(*args, **kwargs):
        raise _TrackingStarted(kwargs["group"])

    monkeypatch.setattr(wandb_utils, "init_run", init_run)
    monkeypatch.setattr(wandb_utils, "create_slurm_config", dict)
    # The runners set this variable; monkeypatch restores it afterwards.
    monkeypatch.setenv("WANDB_MODE", "disabled")


def _main(experiment):
    path = resolve_root_dir() / "experiments" / experiment / "run.py"
    return runpy.run_path(str(path))["main"]


@pytest.mark.parametrize("experiment", DOWNSTREAM)
@pytest.mark.parametrize("source_split_seed", [None, 17])
@pytest.mark.parametrize("group", [None, "rerun/group"])
def test_downstream_split_seed_and_group(
    tmp_path, monkeypatch, experiment, source_split_seed, group
):
    # A config from before --split-seed existed has only `seed`.
    config = {
        "experiment": SOURCE_EXPERIMENT,
        "dataset": "eurosat",
        "seed": 43,
        "limit_images": None,
    }
    if source_split_seed is not None:
        config["split_seed"] = source_split_seed
    expected = 43 if source_split_seed is None else source_split_seed
    splits = synthetic_splits("eurosat", expected)
    (tmp_path / "config.json").write_text(json.dumps(config))
    for name in ("train", "val"):
        write_embeddings(tmp_path, name, getattr(splits, name))
    seeds = []

    def load(*, root, seed, download):
        seeds.append(seed)
        return splits

    module = importlib.import_module("cpsc5800project.data.eurosat")
    monkeypatch.setattr(module, "load_eurosat", load)
    _stop_at_tracking(monkeypatch)
    argv = [
        "--embedding-dir",
        str(tmp_path),
        "--output-dir",
        str(tmp_path / "output"),
        "--real",
    ]
    if group is not None:
        argv += ["--wandb-group", group]
    if "knn" in experiment or "full-labels" in experiment:
        # The synthetic 1% subset holds only ten images.
        argv += ["--k-values", "1"]
    with pytest.raises(_TrackingStarted) as stopped:
        _main(experiment)(argv)
    assert seeds == [expected]
    assert stopped.value.group == (group or experiment)


@pytest.mark.parametrize("group", [None, "rerun/group"])
@pytest.mark.parametrize("split_seed", [None, 42])
def test_sscl_split_seed_and_group(tmp_path, monkeypatch, group, split_seed):
    seeds = []

    def load(*, root, seed, **kwargs):
        seeds.append(seed)
        return synthetic_splits("eurosat", seed)

    module = importlib.import_module("cpsc5800project.data.eurosat")
    monkeypatch.setattr(module, "load_eurosat", load)
    models = importlib.import_module("cpsc5800project.models.resnet50")
    monkeypatch.setattr(
        models,
        "initialize_encoders",
        lambda weights: (torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)),
    )
    _stop_at_tracking(monkeypatch)
    output = tmp_path / "output"
    argv = [
        "--dataset",
        "eurosat",
        "--seed",
        "43",
        "--device",
        "cpu",
        "--output-dir",
        str(output),
        "--checkpoint-dir",
        str(tmp_path / "checkpoints"),
        "--real",
    ]
    if split_seed is not None:
        argv += ["--split-seed", str(split_seed)]
    if group is not None:
        argv += ["--wandb-group", group]
    with pytest.raises(_TrackingStarted) as stopped:
        _main(SOURCE_EXPERIMENT)(argv)
    expected = 43 if split_seed is None else split_seed
    assert seeds == [expected]
    config = json.loads((output / "config.json").read_text())
    assert config["seed"] == 43
    assert config["split_seed"] == expected
    assert stopped.value.group == (group or SOURCE_EXPERIMENT)


def test_eurosat_partitions_depend_only_on_split_seed(tmp_path):
    for class_name in ("AnnualCrop", "Forest"):
        directory = tmp_path / "eurosat" / "2750" / class_name
        directory.mkdir(parents=True)
        for index in range(30):
            (directory / f"{index}.jpg").touch()
    torch.manual_seed(43)
    first = load_eurosat(tmp_path, seed=42)
    torch.manual_seed(44)
    second = load_eurosat(tmp_path, seed=42)
    for name in ("train", "val", "test"):
        assert getattr(first, name).indices == getattr(second, name).indices
