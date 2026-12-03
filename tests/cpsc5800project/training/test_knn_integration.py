"""Check KNN results, reference alignment, and matched-label comparisons."""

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

from cpsc5800project.training.knn import evaluate_knn, fit_knn
from cpsc5800project.utils.path import resolve_root_dir

EXPERIMENT = "2026-12-01_knn-probe"
SOURCE_EXPERIMENT = "2026-11-25_resnet50-sscl"


def _runner(experiment=EXPERIMENT):
    return runpy.run_path(
        str(resolve_root_dir() / "experiments" / experiment / "run.py")
    )["main"]


@pytest.mark.parametrize("dataset", ["eurosat", "pathmnist"])
@pytest.mark.parametrize("evaluate_test", [False, True])
def test_complete_knn_pipeline(tmp_path, monkeypatch, dataset, evaluate_test):
    split_seed = 17
    label_seed = 29 if evaluate_test else split_seed
    metric = (
        "cosine" if dataset == "pathmnist" and evaluate_test else "euclidean"
    )
    splits = synthetic_splits(dataset, split_seed)
    directory = tmp_path / "sscl_run"
    directory.mkdir()
    data_root = tmp_path / "datasets"
    output = tmp_path / "knn_run"
    config = {
        "experiment": SOURCE_EXPERIMENT,
        "dataset": dataset,
        "seed": split_seed,
        "limit_images": None,
    }
    (directory / "config.json").write_text(json.dumps(config))
    for name in ("train", "val"):
        write_embeddings(directory, name, getattr(splits, name))
    if evaluate_test:
        write_embeddings(directory, "test", splits.test)

    def load(*, root, seed, download):
        assert root == data_root
        assert seed == split_seed
        assert download is False
        return splits

    module = importlib.import_module(f"cpsc5800project.data.{dataset}")
    monkeypatch.setattr(module, f"load_{dataset}", load)
    main = _runner()
    load_embeddings = main.__globals__["load_paired_embeddings"]
    loaded = []

    def check_load(path, partition):
        if path.name == "test_embeddings.pt":
            assert evaluate_test
            with (output / "validation_trials.csv").open() as file:
                assert len(list(csv.DictReader(file))) == 8
        loaded.append(path.name)
        return load_embeddings(path, partition)

    monkeypatch.setitem(main.__globals__, "load_paired_embeddings", check_load)
    common_args = [
        "--embedding-dir",
        str(directory),
        "--data-root",
        str(data_root),
    ]
    argv = common_args + [
        "--output-dir",
        str(output),
        "--k-values",
        "1",
        "3",
        "--metric",
        metric,
    ]
    if evaluate_test:
        argv += ["--evaluate-test", "--label-seed", str(label_seed)]
    main(argv)

    expected_loads = ["train_embeddings.pt", "val_embeddings.pt"]
    if evaluate_test:
        expected_loads.append("test_embeddings.pt")
    assert loaded == expected_loads
    assert not data_root.exists()
    run_config = json.loads((output / "config.json").read_text())
    assert run_config["split_seed"] == split_seed
    assert run_config["label_seed"] == label_seed
    assert run_config["metric"] == metric
    assert run_config["source_config"] == config
    assert run_config["selection_metric"] == "val_accuracy"
    metrics = ("accuracy", "macro_f1", "macro_precision", "macro_recall")
    assert run_config["classification_metrics"] == list(metrics)
    indices = json.loads((output / "labeled_indices.json").read_text())
    for fraction in (0.01, 0.1):
        expected = splits.labeled_train(fraction, seed=label_seed)
        assert indices[f"{fraction:.0%}"] == expected.indices
        assert len(expected) == round(len(splits.train) * fraction)

    summary = json.loads((output / "summary.json").read_text())
    assert summary["dataset"] == dataset
    assert summary["test_evaluated"] == evaluate_test
    assert len(summary["probes"]) == 4
    for row in summary["probes"]:
        fraction = row["label_fraction"]
        encoder = row["encoder"]
        expected = splits.labeled_train(fraction, seed=label_seed)
        assert row["train_count"] == len(expected)
        assert row["val_count"] == len(splits.val)
        assert row["val_accuracy"] == 1.0
        assert row["val_macro_f1"] == 1.0
        assert row["val_macro_precision"] == 1.0
        assert row["val_macro_recall"] == 1.0
        assert row["k"] == 1
        if evaluate_test:
            assert row["test_count"] == len(splits.test)
            assert row["test_accuracy"] == 1.0
            assert row["test_macro_f1"] == 1.0
            assert row["test_macro_precision"] == 1.0
            assert row["test_macro_recall"] == 1.0
        else:
            assert not any(key.startswith("test_") for key in row)
        checkpoint = torch.load(output / row["checkpoint"], weights_only=True)
        assert checkpoint["source_indices"].tolist() == expected.indices
        assert checkpoint["reference_targets"].tolist() == expected.targets
        torch.testing.assert_close(
            checkpoint["reference_features"], make_features(expected)[encoder]
        )
        assert checkpoint["weights"] == "uniform"
        assert checkpoint["metric"] == metric
        classifier = fit_knn(
            checkpoint["reference_features"],
            checkpoint["reference_targets"],
            k=checkpoint["k"],
            metric=checkpoint["metric"],
        )
        score = evaluate_knn(
            classifier,
            make_features(splits.val)[encoder],
            torch.tensor(splits.val.targets),
        )
        assert score.accuracy == row["val_accuracy"]
        assert score.macro_f1 == row["val_macro_f1"]
        assert score.macro_precision == row["val_macro_precision"]
        assert score.macro_recall == row["val_macro_recall"]

    with (output / "validation_trials.csv").open() as file:
        trials = list(csv.DictReader(file))
    assert len(trials) == 8
    for row in trials:
        assert not any(key.startswith("test_") for key in row)
        for metric in metrics:
            assert 0.0 <= float(row[f"val_{metric}"]) <= 1.0
    with pytest.raises(FileExistsError):
        main(argv)
    assert json.loads((output / "summary.json").read_text()) == summary

    # Confirm the two classification methods share training references.
    if dataset == "eurosat" and not evaluate_test:
        linear_output = tmp_path / "linear_run"
        _runner("2026-12-01_linear-probe")(
            common_args
            + ["--output-dir", str(linear_output), "--c-values", "1"]
        )
        assert (
            json.loads((linear_output / "labeled_indices.json").read_text())
            == indices
        )


def test_knn_rejects_partial_source_run_before_fitting(tmp_path):
    config = {
        "experiment": SOURCE_EXPERIMENT,
        "dataset": "eurosat",
        "seed": 42,
        "limit_images": 4,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))

    with pytest.raises(ValueError, match="complete SSCL embeddings"):
        _runner()(["--embedding-dir", str(tmp_path)])
