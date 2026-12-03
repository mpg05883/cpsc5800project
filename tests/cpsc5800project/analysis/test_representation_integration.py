"""Run representation analysis on generated paired embedding files."""

import csv
import importlib
import json
import runpy

import numpy as np
import pytest
import torch
from helpers.probe_data import (
    make_features,
    synthetic_splits,
    write_embeddings,
)
from PIL import Image

from cpsc5800project.analysis.representation import (
    sample_projection_rows,
    score_clusters,
)
from cpsc5800project.utils.path import resolve_root_dir

EXPERIMENT = "2026-12-01_embedding-organization"
SOURCE_EXPERIMENT = "2026-11-25_resnet50-sscl"


def _runner():
    return runpy.run_path(
        str(resolve_root_dir() / "experiments" / EXPERIMENT / "run.py")
    )["main"]


@pytest.mark.parametrize("dataset", ["eurosat", "pathmnist"])
@pytest.mark.parametrize("evaluate_test", [False, True])
def test_complete_embedding_analysis(
    tmp_path, monkeypatch, dataset, evaluate_test
):
    # One complete run exercises both real projection implementations.
    projections = "both" if dataset == "eurosat" and evaluate_test else "none"
    if projections == "both":
        pytest.importorskip("umap")
    split_seed = 17
    analysis_seed = 29 if evaluate_test else split_seed
    splits = synthetic_splits(dataset, split_seed)
    directory = tmp_path / "sscl_run"
    directory.mkdir()
    data_root = tmp_path / "datasets"
    output = tmp_path / "analysis_run"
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

    def forbid_labeled_subset(*args, **kwargs):
        raise AssertionError("Clustering must use the full unlabeled split.")

    monkeypatch.setattr(type(splits), "labeled_train", forbid_labeled_subset)
    module = importlib.import_module(f"cpsc5800project.data.{dataset}")
    monkeypatch.setattr(module, f"load_{dataset}", load)
    main = _runner()
    load_embeddings = main.__globals__["load_paired_embeddings"]
    real_fit = main.__globals__["fit_kmeans"]
    loaded = []
    fitted = []

    def check_load(path, partition):
        if path.name == "test_embeddings.pt":
            assert evaluate_test and fitted == ["baseline", "sscl"]
            assert (output / "val_assignments.csv").is_file()
            if projections == "both":
                assert (output / "figures" / "umap.png").is_file()
                assert (output / "figures" / "tsne.png").is_file()
        loaded.append(path.name)
        return load_embeddings(path, partition)

    def check_fit(features, **kwargs):
        encoder = ("baseline", "sscl")[len(fitted)]
        torch.testing.assert_close(
            features, make_features(splits.train)[encoder].flip(0)
        )
        assert kwargs == {
            "n_clusters": len(splits.classes),
            "seed": analysis_seed,
            "n_init": 1,
            "max_iter": 10,
        }
        fitted.append(encoder)
        return real_fit(features, **kwargs)

    monkeypatch.setitem(main.__globals__, "load_paired_embeddings", check_load)
    monkeypatch.setitem(main.__globals__, "fit_kmeans", check_fit)
    argv = [
        "--embedding-dir",
        str(directory),
        "--data-root",
        str(data_root),
        "--output-dir",
        str(output),
        "--n-init",
        "1",
        "--max-iter",
        "10",
        "--plot-samples",
        "30",
        "--projections",
        projections,
    ]
    if evaluate_test:
        argv += ["--evaluate-test", "--analysis-seed", str(analysis_seed)]
    main(argv)

    expected_loads = ["train_embeddings.pt", "val_embeddings.pt"]
    if evaluate_test:
        expected_loads.append("test_embeddings.pt")
    assert loaded == expected_loads
    assert fitted == ["baseline", "sscl"]
    assert not data_root.exists()
    run_config = json.loads((output / "config.json").read_text())
    assert run_config["split_seed"] == split_seed
    assert run_config["analysis_seed"] == analysis_seed
    assert run_config["source_config"] == config
    assert run_config["n_clusters"] == len(splits.classes)

    summary = json.loads((output / "summary.json").read_text())
    assert summary["dataset"] == dataset
    assert summary["test_evaluated"] == evaluate_test
    assert len(summary["clustering"]) == 2
    for row in summary["clustering"]:
        assert row["train_count"] == len(splits.train)
        assert row["train_occupied_clusters"] == len(splits.classes)
        assert row["val_count"] == len(splits.val)
        assert row["val_ari"] == row["val_nmi"] == 1.0
        if evaluate_test:
            assert row["test_count"] == len(splits.test)
            assert row["test_ari"] == row["test_nmi"] == 1.0
        else:
            assert not any(key.startswith("test_") for key in row)
        centers = torch.load(output / row["checkpoint"], weights_only=True)
        assert centers["cluster_centers"].shape == (len(splits.classes), 2048)
        assert set(centers) == {"cluster_centers", "n_clusters", "seed"}

    with (output / "clustering_metrics.csv").open() as file:
        metrics = list(csv.DictReader(file))
    assert len(metrics) == 2
    assert all(float(row["val_ari"]) == 1.0 for row in metrics)
    for name in ("val", "test") if evaluate_test else ("val",):
        view = getattr(splits, name)
        with (output / f"{name}_assignments.csv").open() as file:
            assignments = list(csv.DictReader(file))
        assert len(assignments) == 2 * len(view)
        for encoder in ("baseline", "sscl"):
            rows = [row for row in assignments if row["encoder"] == encoder]
            assert [int(row["source_index"]) for row in rows] == view.indices
            labels = [int(row["class_id"]) for row in rows]
            assert labels == view.targets
            clusters = [int(row["cluster_id"]) for row in rows]
            score = score_clusters(labels, clusters)
            assert score.ari == score.nmi == 1.0
    if not evaluate_test:
        assert not (output / "test_assignments.csv").exists()

    metadata = summary["projections"]
    assert metadata["split"] == "val"
    if projections == "both":
        sample = sample_projection_rows(
            len(splits.val), 30, seed=analysis_seed
        )
        expected = [splits.val.indices[index] for index in sample]
        expected_labels = [splits.val.targets[index] for index in sample]
        indices = json.loads((output / "projection_indices.json").read_text())
        assert indices == {"split": "val", "source_indices": expected}
        assert metadata["sample_count"] == 30
        assert metadata["methods"] == ["umap", "tsne"]
        with (output / "projection_points.csv").open() as file:
            points = list(csv.DictReader(file))
        assert len(points) == 120
        for method in ("umap", "tsne"):
            for encoder in ("baseline", "sscl"):
                rows = [
                    row
                    for row in points
                    if row["method"] == method and row["encoder"] == encoder
                ]
                assert [int(row["source_index"]) for row in rows] == expected
                labels = [int(row["class_id"]) for row in rows]
                assert labels == expected_labels
                coordinates = [
                    [float(row["x"]), float(row["y"])] for row in rows
                ]
                assert np.isfinite(coordinates).all()
            with Image.open(output / "figures" / f"{method}.png") as figure:
                assert figure.format == "PNG"
    else:
        assert metadata["methods"] == []
        assert metadata["sample_count"] == 0
        assert not (output / "projection_points.csv").exists()

    with pytest.raises(FileExistsError):
        main(argv)
    assert json.loads((output / "summary.json").read_text()) == summary


def test_rejects_partial_source_before_fitting(tmp_path):
    config = {
        "experiment": SOURCE_EXPERIMENT,
        "dataset": "eurosat",
        "seed": 42,
        "limit_images": 4,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="complete SSCL embeddings"):
        _runner()(["--embedding-dir", str(tmp_path)])
