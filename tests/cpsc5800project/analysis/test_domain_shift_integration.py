"""Run the diagnostic on probes fitted from generated features."""

import csv
import importlib
import json
import runpy

import pytest
from helpers.probe_data import (
    image_splits,
    write_embeddings,
)

from cpsc5800project.utils.path import resolve_root_dir

EXPERIMENT = "2026-12-03_probe-full-labels"


def _main(script):
    return runpy.run_path(
        str(resolve_root_dir() / "experiments" / EXPERIMENT / script)
    )["main"]


@pytest.fixture
def probe_run(tmp_path, monkeypatch):
    splits = image_splits(seed=17)
    embeddings = tmp_path / "sscl_run"
    embeddings.mkdir()
    (embeddings / "config.json").write_text(
        json.dumps(
            {
                "experiment": "2026-11-25_resnet50-sscl",
                "dataset": "pathmnist",
                "seed": 17,
                "limit_images": None,
            }
        )
    )
    for name in ("train", "val", "test"):
        write_embeddings(embeddings, name, getattr(splits, name))
    module = importlib.import_module("cpsc5800project.data.pathmnist")
    monkeypatch.setattr(module, "load_pathmnist", lambda **_: splits)

    output = tmp_path / "probe_run"
    _main("run.py")(
        [
            "--embedding-dir",
            str(embeddings),
            "--output-dir",
            str(output),
            "--c-values",
            "1",
            "--k-values",
            "1",
            "--evaluate-test",
        ]
    )
    return output


def _read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def test_writes_color_and_class_reports(probe_run, tmp_path):
    output = tmp_path / "shift"

    _main("analyze_domain_shift.py")(
        ["--probe-dir", str(probe_run), "--output-dir", str(output)]
    )

    colors = _read(output / "color_stats.csv")
    assert {row["split"] for row in colors} == {"train", "val", "test"}
    scores = _read(output / "class_scores.csv")
    # 24 probes x 2 evaluation splits x 9 classes.
    assert len(scores) == 432
    assert {float(row["recall"]) for row in scores} == {1.0}
    assert (output / "color_histograms.png").stat().st_size > 0


def test_rejects_predictions_that_differ_from_the_saved_scores(
    probe_run, tmp_path
):
    path = probe_run / "summary.json"
    summary = json.loads(path.read_text())
    summary["probes"][0]["test_accuracy"] = 0.5
    path.write_text(json.dumps(summary))

    with pytest.raises(RuntimeError, match="does not match"):
        _main("analyze_domain_shift.py")(
            [
                "--probe-dir",
                str(probe_run),
                "--output-dir",
                str(tmp_path / "shift"),
            ]
        )


def test_records_inputs_and_code_commit(probe_run, tmp_path):
    output = tmp_path / "shift"

    _main("analyze_domain_shift.py")(
        ["--probe-dir", str(probe_run), "--output-dir", str(output)]
    )

    config = json.loads((output / "config.json").read_text())
    assert config["probe_dir"] == str(probe_run)
    assert config["dataset"] == "pathmnist"
    assert config["split_seed"] == config["label_seed"] == 17
    assert {"embedding_dir", "data_root", "code_commit"} <= config.keys()


def test_skips_test_when_the_probe_run_did_not_evaluate_it(
    probe_run, tmp_path
):
    path = probe_run / "summary.json"
    summary = json.loads(path.read_text())
    summary["test_evaluated"] = False
    path.write_text(json.dumps(summary))
    output = tmp_path / "shift"

    _main("analyze_domain_shift.py")(
        ["--probe-dir", str(probe_run), "--output-dir", str(output)]
    )

    for name in ("class_scores.csv", "color_stats.csv"):
        assert "test" not in {row["split"] for row in _read(output / name)}
