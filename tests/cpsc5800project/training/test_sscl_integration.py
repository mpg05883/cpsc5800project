"""Run the complete SSCL feature pipeline on generated local datasets."""

import csv
import json
import runpy
from collections import OrderedDict

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from cpsc5800project.data.eurosat import load_eurosat
from cpsc5800project.data.pathmnist import load_pathmnist
from cpsc5800project.models import resnet50 as model_module
from cpsc5800project.utils.path import resolve_root_dir


def _tiny_resnet50(*, weights):
    """Retain the encoder interface without real ResNet compute.

    Do not download weights.
    """
    assert weights == model_module.IMAGENET_WEIGHTS
    return nn.Sequential(
        OrderedDict(
            [
                ("pool", nn.AdaptiveAvgPool2d(1)),
                ("flatten", nn.Flatten()),
                ("features", nn.Linear(3, 2048)),
                ("bn", nn.BatchNorm1d(2048)),
                ("fc", nn.Linear(2048, 1000)),
            ]
        )
    )


def _make_eurosat(root):
    for class_name in ("AnnualCrop", "Forest"):
        directory = root / "eurosat" / "2750" / class_name
        directory.mkdir(parents=True)
        for index in range(10):
            Image.new("RGB", (64, 64), (index * 20, 60, 100)).save(
                directory / f"{index}.jpg"
            )
    return load_eurosat


def _make_pathmnist(root, monkeypatch):
    medmnist = pytest.importorskip("medmnist")
    counts = {"train": 5, "val": 2, "test": 2}
    monkeypatch.setitem(medmnist.INFO["pathmnist"], "n_samples", counts)
    arrays = {}
    for name, count in counts.items():
        arrays[f"{name}_images"] = np.stack(
            [
                np.full((64, 64, 3), 20 + index * 30, dtype=np.uint8)
                for index in range(count)
            ]
        )
        arrays[f"{name}_labels"] = (
            np.arange(count, dtype=np.uint8)[:, None] % 2
        )
    directory = root / "pathmnist"
    directory.mkdir(parents=True)
    np.savez(directory / "pathmnist_64.npz", **arrays)
    return load_pathmnist


@pytest.mark.parametrize("name", ["eurosat", "pathmnist"])
def test_sscl_runner_saves_aligned_encoder_only_results(
    name, tmp_path, monkeypatch, capsys
):
    data_root = tmp_path / "inputs"
    load = (
        _make_eurosat(data_root)
        if name == "eurosat"
        else _make_pathmnist(data_root, monkeypatch)
    )
    monkeypatch.setattr(model_module, "resnet50", _tiny_resnet50)
    script = (
        resolve_root_dir()
        / "experiments"
        / "2026-11-25_resnet50-sscl"
        / "run.py"
    )
    main = runpy.run_path(str(script))["main"]
    output = tmp_path / "output"
    argv = [
        "--dataset",
        name,
        "--data-root",
        str(data_root),
        "--output-dir",
        str(output),
        "--device",
        "cpu",
        "--epochs",
        "1",
        "--batch-size",
        "2",
        "--limit-images",
        "3",
    ]
    main(argv)
    assert "SSCL complete:" in capsys.readouterr().out
    config = json.loads((output / "config.json").read_text())
    assert config["weights"] == "IMAGENET1K_V2"
    assert config["seed"] == 42
    assert config["adaptation_images"] == 3
    assert not config["real"]
    with (output / "losses.csv").open(newline="") as handle:
        losses = list(csv.DictReader(handle))
    assert len(losses) == 1
    assert losses[0]["images"] == "2"
    assert losses[0]["batches"] == "1"

    baseline_state = torch.load(
        output / "checkpoints" / "baseline_encoder.pt", weights_only=True
    )
    adapted_state = torch.load(
        output / "checkpoints" / "sscl_encoder.pt", weights_only=True
    )
    assert baseline_state.keys() == adapted_state.keys()
    assert not any(key.startswith("fc.") for key in adapted_state)
    assert baseline_state["bn.num_batches_tracked"].item() == 0
    assert adapted_state["bn.num_batches_tracked"].item() == 1
    assert not torch.equal(
        baseline_state["features.weight"], adapted_state["features.weight"]
    )

    encoder = _tiny_resnet50(weights=model_module.IMAGENET_WEIGHTS)
    encoder.fc = nn.Identity()
    encoder.load_state_dict(baseline_state)
    encoder.eval()
    preprocess = model_module.IMAGENET_WEIGHTS.transforms()
    splits = load(
        root=data_root, train_transform=preprocess, eval_transform=preprocess
    )
    summary = json.loads((output / "summary.json").read_text())
    assert summary["embedding_counts"] == {"train": 3, "val": 2, "test": 2}
    for name in ("train", "val", "test"):
        split = getattr(splits, name)
        count = min(3, len(split))
        embeddings = torch.load(
            output / f"{name}_embeddings.pt", weights_only=True
        )
        assert set(embeddings) == {"baseline", "sscl", "source_indices"}
        assert embeddings["source_indices"].tolist() == split.indices[:count]
        assert embeddings["baseline"].shape == (count, 2048)
        assert embeddings["sscl"].shape == (count, 2048)
        images = torch.stack([split[i][0] for i in range(count)])
        with torch.inference_mode():
            torch.testing.assert_close(embeddings["baseline"], encoder(images))

    with pytest.raises(FileExistsError):
        main(argv)
    assert json.loads((output / "summary.json").read_text()) == summary
