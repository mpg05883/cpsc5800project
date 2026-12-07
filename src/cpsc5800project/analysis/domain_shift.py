"""Describe differences between dataset partitions and per-class errors."""

from collections.abc import Sequence

import numpy as np
from torch.utils.data import Dataset

CHANNELS = ("red", "green", "blue")


def image_colors(view: Dataset) -> tuple[np.ndarray, np.ndarray]:
    """Return per-image RGB means and a pooled intensity histogram.

    Means are in [0, 1] with shape [N, 3]. The histogram holds pixel counts
    with shape [3, 256]. The view must return untransformed RGB images.
    """
    means = np.zeros((len(view), 3))
    histogram = np.zeros((3, 256), dtype=np.int64)
    for index in range(len(view)):
        image, _ = view[index]
        pixels = np.asarray(image).reshape(-1, 3)
        means[index] = pixels.mean(axis=0) / 255.0
        for channel in range(3):
            histogram[channel] += np.bincount(
                pixels[:, channel], minlength=256
            )
    return means, histogram


def color_rows(view: Dataset, means: np.ndarray | None = None) -> list[dict]:
    """Summarize per-image mean colors for all images and for each class.

    Compare classes as well as the total, because partitions can differ in
    class balance. ``std`` is the spread of image means, not of pixels.
    """
    if means is None:
        means, _ = image_colors(view)
    targets = np.asarray(view.targets)
    groups = [("all", np.ones(len(targets), dtype=bool))] + [
        (name, targets == label) for label, name in enumerate(view.classes)
    ]
    rows = []
    for name, selected in groups:
        if not selected.any():
            continue
        row = {"class_name": name, "count": int(selected.sum())}
        for channel, color in enumerate(CHANNELS):
            values = means[selected, channel]
            row[f"{color}_mean"] = float(values.mean())
            row[f"{color}_std"] = float(values.std())
        rows.append(row)
    return rows


def class_rows(
    targets: np.ndarray, predictions: np.ndarray, classes: Sequence[str]
) -> list[dict]:
    """Report recall, precision and the most frequent error for each class.

    Class IDs index ``classes``. Undefined scores are zero.
    """
    count = len(classes)
    matrix = np.zeros((count, count), dtype=np.int64)
    np.add.at(matrix, (targets, predictions), 1)
    rows = []
    for label, name in enumerate(classes):
        correct = int(matrix[label, label])
        support = int(matrix[label].sum())
        predicted = int(matrix[:, label].sum())
        errors = matrix[label].copy()
        errors[label] = 0
        worst = int(errors.argmax())
        rows.append(
            {
                "class_name": name,
                "count": support,
                "recall": correct / support if support else 0.0,
                "precision": correct / predicted if predicted else 0.0,
                "top_confusion": classes[worst] if errors[worst] else "",
                "top_confusion_count": int(errors[worst]),
            }
        )
    return rows
