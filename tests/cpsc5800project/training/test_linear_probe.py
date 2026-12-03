"""Test the linear classifier, regularization, and validation selection."""

import warnings

import numpy as np
import pytest
import torch
from sklearn.exceptions import ConvergenceWarning

from cpsc5800project.training import linear_probe
from cpsc5800project.training.linear_probe import (
    evaluate_linear_probe,
    select_linear_probe,
    validate_probe_settings,
)


def _samples(repeats):
    labels = torch.arange(3).repeat(repeats)
    return 4 * torch.eye(3)[labels], labels


def test_learns_multiclass_linear_probe_and_breaks_validation_ties():
    train, train_targets = _samples(4)
    val, val_targets = _samples(2)
    before = train.clone()
    trials = []

    selected = select_linear_probe(
        train,
        train_targets,
        val,
        val_targets,
        c_values=[10, 0.1, 1],
        on_trial=trials.append,
    )

    assert [trial.c for trial in trials] == [0.1, 1, 10]
    assert all(trial.converged for trial in trials)
    assert all(trial.validation.accuracy == 1.0 for trial in trials)
    assert selected.trial.c == 0.1
    assert selected.classifier.coef_.shape == (3, 3)
    assert selected.classifier.intercept_.shape == (3,)
    assert torch.equal(train, before)
    score = evaluate_linear_probe(selected.classifier, val, val_targets)
    assert (score.correct, score.count, score.accuracy) == (6, 6, 1.0)
    assert score.macro_f1 == score.macro_precision == score.macro_recall == 1.0


def test_stronger_l2_regularization_shrinks_weights():
    train, train_targets = _samples(8)
    val, val_targets = _samples(2)

    def weight_norm(c):
        selected = select_linear_probe(
            train, train_targets, val, val_targets, c_values=[c]
        )
        return np.linalg.norm(selected.classifier.coef_)

    assert weight_norm(0.001) < weight_norm(100)


def test_selects_best_validation_candidate_without_fitting_validation(
    monkeypatch,
):
    train, train_targets = _samples(4)
    val, val_targets = _samples(2)
    fitted = []

    class FakeClassifier:
        def __init__(self, *, C, solver, max_iter):
            assert solver == "lbfgs"
            self.c = C

        def fit(self, features, targets):
            np.testing.assert_array_equal(features, train.numpy())
            np.testing.assert_array_equal(targets, train_targets.numpy())
            self.classes_ = np.arange(3)
            self.n_iter_ = np.array([5])
            fitted.append(self.c)
            if self.c == 10:
                warnings.warn("did not converge", ConvergenceWarning)

        def predict(self, features):
            np.testing.assert_array_equal(features, val.numpy())
            assert self.c != 10  # Do not score a failed candidate.
            if self.c == 0.1:
                return np.zeros(len(features), dtype=int)
            return val_targets.numpy()

    monkeypatch.setattr(linear_probe, "LogisticRegression", FakeClassifier)
    trials = []
    selected = select_linear_probe(
        train,
        train_targets,
        val,
        val_targets,
        c_values=[0.1, 1, 10],
        on_trial=trials.append,
    )

    assert fitted == [0.1, 1, 10]
    assert selected.trial.c == 1
    assert trials[0].validation.accuracy == pytest.approx(1 / 3)
    assert trials[0].validation.macro_precision == pytest.approx(1 / 9)
    assert trials[0].validation.macro_recall == pytest.approx(1 / 3)
    assert trials[0].validation.macro_f1 == pytest.approx(1 / 6)
    assert not trials[-1].converged
    assert trials[-1].validation is None

    with pytest.raises(RuntimeError, match="No linear probe converged"):
        select_linear_probe(
            train, train_targets, val, val_targets, c_values=[10]
        )


@pytest.mark.parametrize(
    "values", [[], [0], [-1], [float("nan")], [float("inf")], [1, 1]]
)
def test_rejects_invalid_regularization_settings(values):
    with pytest.raises(ValueError, match="C values"):
        validate_probe_settings(values, 100)


def test_rejects_nonpositive_iteration_limit():
    with pytest.raises(ValueError, match="max_iter"):
        validate_probe_settings([1], 0)


def test_rejects_misaligned_targets_and_incompatible_feature_dimensions():
    train, train_targets = _samples(4)
    val, val_targets = _samples(2)
    with pytest.raises(ValueError, match="features and .* targets"):
        select_linear_probe(train, train_targets[:-1], val, val_targets)
    with pytest.raises(ValueError, match="feature dimensions differ"):
        select_linear_probe(train, train_targets, val[:, :2], val_targets)


def test_evaluation_rejects_unseen_classes():
    train, train_targets = _samples(4)
    val, val_targets = _samples(2)
    selected = select_linear_probe(
        train, train_targets, val, val_targets, c_values=[1]
    )
    with pytest.raises(ValueError, match="unseen class"):
        evaluate_linear_probe(selected.classifier, val, val_targets + 1)
