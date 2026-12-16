"""Check color summaries and per-class scores on tiny generated inputs."""

import numpy as np
import pytest
from PIL import Image

from cpsc5800project.analysis.domain_shift import (
    class_rows,
    color_rows,
)


class _View:
    classes = ("red", "blue")

    def __init__(self, colors, targets):
        self._colors = colors
        self.targets = targets

    def __len__(self):
        return len(self._colors)

    def __getitem__(self, index):
        image = Image.new("RGB", (64, 64), self._colors[index])
        return image, self.targets[index]


def test_color_rows_summarize_each_class_and_all_images():
    view = _View([(255, 0, 0), (51, 0, 0), (0, 0, 255)], [0, 0, 1])

    rows = {row["class_name"]: row for row in color_rows(view)}

    assert set(rows) == {"all", "red", "blue"}
    assert rows["red"]["count"] == 2
    assert rows["red"]["red_mean"] == pytest.approx(0.6)
    assert rows["red"]["red_std"] == pytest.approx(0.4)
    assert rows["blue"]["blue_mean"] == pytest.approx(1.0)
    assert rows["all"]["count"] == 3
    assert rows["all"]["red_mean"] == pytest.approx(0.4)


def test_color_rows_skip_a_class_without_images():
    view = _View([(255, 0, 0)], [0])

    assert [row["class_name"] for row in color_rows(view)] == ["all", "red"]


def test_class_rows_report_recall_precision_and_main_confusion():
    targets = np.array([0, 0, 0, 1])
    predictions = np.array([0, 1, 1, 1])

    first, second = class_rows(targets, predictions, ("a", "b"))

    assert first["count"] == 3
    assert first["recall"] == pytest.approx(1 / 3)
    assert first["precision"] == pytest.approx(1.0)
    assert first["top_confusion"] == "b"
    assert first["top_confusion_count"] == 2
    assert second["recall"] == pytest.approx(1.0)
    assert second["precision"] == pytest.approx(1 / 3)
    assert second["top_confusion"] == ""
    assert second["top_confusion_count"] == 0
