"""Test top-1 accuracy and class-macro evaluation scores."""

import numpy as np
import pytest

from cpsc5800project.training.probe_metrics import (
    score_predictions,
    score_record,
)


def test_imbalanced_classes_receive_equal_macro_weight():
    targets = np.array([0, 0, 0, 0, 1, 1, 2, 2])
    predictions = np.array([0, 0, 0, 1, 0, 1, 0, 0])
    score = score_predictions(targets, predictions, np.arange(3))

    # Per-class precision: (1/2, 1/2, 0). Recall: (3/4, 1/2, 0).
    # Per-class F1: (3/5, 1/2, 0), including the unpredicted class.
    assert (score.correct, score.count, score.accuracy) == (4, 8, 0.5)
    assert score.macro_precision == pytest.approx(1 / 3)
    assert score.macro_recall == pytest.approx(5 / 12)
    assert score.macro_f1 == pytest.approx(11 / 30)
    assert score_record(score, "val") == {
        "val_correct": 4,
        "val_count": 8,
        "val_accuracy": 0.5,
        "val_macro_f1": pytest.approx(11 / 30),
        "val_macro_precision": pytest.approx(1 / 3),
        "val_macro_recall": pytest.approx(5 / 12),
    }


def test_known_class_missing_from_evaluation_is_included_in_macro_average():
    score = score_predictions(
        np.array([2, 2, 5]), np.array([2, 2, 5]), np.array([2, 5, 9])
    )
    assert score.accuracy == 1.0
    assert score.macro_precision == pytest.approx(2 / 3)
    assert score.macro_recall == pytest.approx(2 / 3)
    assert score.macro_f1 == pytest.approx(2 / 3)


def test_perfect_predictions_have_all_metrics_equal_to_one():
    classes = np.array([0, 1, 2])
    score = score_predictions(classes, classes, classes)
    assert score_record(score, "test") == {
        "test_correct": 3,
        "test_count": 3,
        "test_accuracy": 1.0,
        "test_macro_f1": 1.0,
        "test_macro_precision": 1.0,
        "test_macro_recall": 1.0,
    }


def test_failed_trial_has_missing_scores_not_zeros():
    assert score_record(None, "val") == {
        "val_correct": None,
        "val_count": None,
        "val_accuracy": None,
        "val_macro_f1": None,
        "val_macro_precision": None,
        "val_macro_recall": None,
    }


@pytest.mark.parametrize(
    "targets,predictions,classes,message",
    [
        ([], [], [0], "nonempty 1D"),
        ([0, 1], [0], [0, 1], "matching nonempty"),
        ([[0], [1]], [[0], [1]], [0, 1], "nonempty 1D"),
        ([0], [0], [], "unique class IDs"),
        ([0], [0], [[0]], "unique class IDs"),
        ([0], [0], [0, 0], "unique class IDs"),
        ([1], [0], [0], "Evaluation targets contain an unseen class"),
        ([0], [1], [0], "Predictions contain an unseen class"),
    ],
)
def test_rejects_invalid_class_vectors(targets, predictions, classes, message):
    with pytest.raises(ValueError, match=message):
        score_predictions(targets, predictions, classes)
