"""Exercise the multi-fraction probe runner on generated features."""

import csv
import importlib
import json
import runpy

import pytest
import torch
from helpers.probe_data import (
    make_features,
    synthetic_splits,
    write_embeddings,
)

from cpsc5800project.utils.path import resolve_root_dir

EXPERIMENT = "2026-12-03_probe-full-labels"
SOURCE_EXPERIMENT = "2026-11-25_resnet50-sscl"
VARIANTS = ("logreg-raw", "logreg-scaled", "knn-euclidean", "knn-cosine")
FRACTIONS = (0.01, 0.1, 1.0)


def _runner():
    return runpy.run_path(
        str(resolve_root_dir() / "experiments" / EXPERIMENT / "run.py")
    )["main"]


def _setup(tmp_path, monkeypatch, dataset, split_seed=17, test=False):
    splits = synthetic_splits(dataset, split_seed)
    directory = tmp_path / "sscl_run"
    directory.mkdir()
    config = {
        "experiment": SOURCE_EXPERIMENT,
        "dataset": dataset,
        "seed": split_seed,
        "limit_images": None,
    }
    (directory / "config.json").write_text(json.dumps(config))
    for name in ("train", "val", *(("test",) if test else ())):
        write_embeddings(directory, name, getattr(splits, name))

    def load(*, root, seed, download):
        assert seed == split_seed
        assert download is False
        return splits

    module = importlib.import_module(f"cpsc5800project.data.{dataset}")
    monkeypatch.setattr(module, f"load_{dataset}", load)
    return splits, directory, config


def _argv(directory, output, *extra):
    return [
        "--embedding-dir",
        str(directory),
        "--data-root",
        str(directory.parent / "datasets"),
        "--output-dir",
        str(output),
        "--c-values",
        "0.1",
        "1",
        "--k-values",
        "1",
        "3",
        *extra,
    ]


@pytest.mark.parametrize("dataset", ["eurosat", "pathmnist"])
@pytest.mark.parametrize("evaluate_test", [False, True])
def test_all_variants_and_fractions(
    tmp_path, monkeypatch, dataset, evaluate_test
):
    splits, directory, config = _setup(
        tmp_path, monkeypatch, dataset, test=evaluate_test
    )
    output = tmp_path / "probe_run"
    main = _runner()
    load_embeddings = main.__globals__["load_paired_embeddings"]
    loaded = []

    def check_load(path, partition):
        if path.name == "test_embeddings.pt":
            assert evaluate_test
            with (output / "validation_trials.csv").open() as file:
                # 4 variants x 3 fractions x 2 encoders x 2 candidates.
                assert len(list(csv.DictReader(file))) == 48
        loaded.append(path.name)
        return load_embeddings(path, partition)

    monkeypatch.setitem(main.__globals__, "load_paired_embeddings", check_load)
    extra = ["--evaluate-test"] if evaluate_test else []
    main(_argv(directory, output, *extra))

    expected = ["train_embeddings.pt", "val_embeddings.pt"]
    assert loaded == expected + (
        ["test_embeddings.pt"] if evaluate_test else []
    )
    run_config = json.loads((output / "config.json").read_text())
    assert run_config["source_config"] == config
    assert run_config["label_fractions"] == list(FRACTIONS)
    indices = json.loads((output / "labeled_indices.json").read_text())
    for fraction, key in zip(FRACTIONS, ("1%", "10%", "100%")):
        want = splits.labeled_train(fraction, seed=17).indices
        assert indices[key] == want
    assert indices["100%"] == splits.train.indices

    summary = json.loads((output / "summary.json").read_text())
    assert summary["test_evaluated"] == evaluate_test
    assert len(summary["probes"]) == 24
    assert {row["variant"] for row in summary["probes"]} == set(VARIANTS)
    for row in summary["probes"]:
        assert row["val_accuracy"] == 1.0
        assert row["val_count"] == len(splits.val)
        assert row["train_count"] == len(
            indices[f"{100 * row['label_fraction']:.6g}%"]
        )
        assert ("test_accuracy" in row) == evaluate_test
        if evaluate_test:
            assert row["test_accuracy"] == 1.0
            assert row["test_count"] == len(splits.test)
        checkpoint = torch.load(output / row["checkpoint"], weights_only=True)
        scaled = row["variant"] == "logreg-scaled"
        assert ("scaler_mean" in checkpoint) == scaled
        if row["variant"].startswith("logreg"):
            assert checkpoint["c"] == 0.1
        else:
            assert checkpoint["k"] == 1
            assert "reference_features" not in checkpoint


def test_scaler_uses_labeled_training_rows_only(tmp_path, monkeypatch):
    splits, directory, _ = _setup(tmp_path, monkeypatch, "eurosat")
    output = tmp_path / "probe_run"
    _runner()(
        _argv(
            directory,
            output,
            "--variants",
            "logreg-scaled",
            "--fractions",
            "0.1",
        )
    )
    summary = json.loads((output / "summary.json").read_text())
    row = next(r for r in summary["probes"] if r["encoder"] == "baseline")
    saved = torch.load(output / row["checkpoint"], weights_only=True)
    subset = splits.labeled_train(0.1, seed=17)
    features = make_features(splits.train)["baseline"]
    rows = torch.tensor(
        [splits.train.indices.index(i) for i in subset.indices]
    )
    expected = features.index_select(0, rows).mean(dim=0)
    assert torch.allclose(saved["scaler_mean"], expected)


def test_rejects_bad_fraction_and_existing_output(tmp_path, monkeypatch):
    _, directory, _ = _setup(tmp_path, monkeypatch, "eurosat")
    main = _runner()
    with pytest.raises(ValueError, match="Fractions"):
        main(_argv(directory, tmp_path / "a", "--fractions", "0", "1"))
    existing = tmp_path / "exists"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        main(_argv(directory, existing))
