"""Check KNN voting, reference fitting, and validation-only selection."""

import numpy as np
import pytest
import torch

from cpsc5800project.training import knn
from cpsc5800project.training.knn import (
    evaluate_knn,
    fit_knn,
    select_knn_probe,
    validate_knn_settings,
)


def test_selects_best_validation_k_using_only_training_references(monkeypatch):
    train = torch.tensor([[0.0], [1.0], [2.0], [10.0], [11.0]])
    train_targets = torch.tensor([0, 1, 0, 1, 1])
    val = torch.tensor([[1.0], [10.0]])
    val_targets = torch.tensor([0, 1])
    before = train.clone()
    fitted = []
    original_fit = knn.KNeighborsClassifier.fit

    def check_fit(classifier, features, targets):
        np.testing.assert_array_equal(features, train.numpy())
        np.testing.assert_array_equal(targets, train_targets.numpy())
        fitted.append(classifier.n_neighbors)
        return original_fit(classifier, features, targets)

    monkeypatch.setattr(knn.KNeighborsClassifier, "fit", check_fit)
    trials = []
    selected = select_knn_probe(
        train,
        train_targets,
        val,
        val_targets,
        k_values=[3, 1],
        on_trial=trials.append,
    )

    assert fitted == [1, 3]
    assert [trial.k for trial in trials] == [1, 3]
    assert [trial.validation.accuracy for trial in trials] == [0.5, 1.0]
    assert trials[0].validation.macro_precision == pytest.approx(0.25)
    assert trials[0].validation.macro_recall == pytest.approx(0.5)
    assert trials[0].validation.macro_f1 == pytest.approx(1 / 3)
    assert selected.trial.k == 3
    assert selected.classifier.n_neighbors == 3
    assert selected.classifier.weights == "uniform"
    assert selected.classifier.metric == "euclidean"
    assert torch.equal(train, before)
    score = evaluate_knn(selected.classifier, val, val_targets)
    assert (score.correct, score.count, score.accuracy) == (2, 2, 1.0)
    assert score.macro_f1 == score.macro_precision == score.macro_recall == 1.0
    assert fitted == [1, 3]  # Evaluation does not refit the references.


def test_equal_validation_accuracy_selects_smaller_k():
    train = torch.tensor([[0.0], [0.1], [0.2], [10.0], [10.1], [10.2]])
    labels = torch.tensor([0, 0, 0, 1, 1, 1])
    val = torch.tensor([[0.15], [10.15]])
    selected = select_knn_probe(
        train, labels, val, torch.tensor([0, 1]), k_values=[3, 1]
    )
    assert selected.trial.validation.accuracy == 1.0
    assert selected.trial.k == 1


def test_uniform_vote_tie_uses_smaller_class_id():
    classifier = fit_knn(
        torch.tensor([[0.0], [2.0]]), torch.tensor([2, 1]), k=2
    )
    prediction = classifier.predict([[0.1]])
    assert prediction.tolist() == [1]


def test_optional_cosine_metric_uses_direction():
    train = torch.tensor([[10.0, 0.0], [1.0, 1.0]])
    labels = torch.tensor([0, 1])
    query = torch.tensor([[1.0, 0.0]])
    target = torch.tensor([0])
    euclidean = fit_knn(train, labels, k=1)
    cosine = fit_knn(train, labels, k=1, metric="cosine")
    assert evaluate_knn(euclidean, query, target).accuracy == 0.0
    assert evaluate_knn(cosine, query, target).accuracy == 1.0


@pytest.mark.parametrize("values", [[], [0], [-1], [1.5], [True], [1, 1]])
def test_rejects_invalid_k_values(values):
    with pytest.raises(ValueError, match="k values"):
        validate_knn_settings(values)


def test_rejects_k_larger_than_reference_set():
    with pytest.raises(ValueError, match="exceeds the 2 labeled"):
        fit_knn(torch.tensor([[0.0], [1.0]]), torch.tensor([0, 1]), k=3)


def test_rejects_unsupported_distance_metric():
    with pytest.raises(ValueError, match="Distance metric"):
        validate_knn_settings([1], metric="invalid")


def test_rejects_misaligned_targets_and_feature_dimensions():
    train = torch.tensor([[0.0], [1.0]])
    labels = torch.tensor([0, 1])
    with pytest.raises(ValueError, match="features and .* targets"):
        fit_knn(train, labels[:1], k=1)
    with pytest.raises(ValueError, match="feature dimensions differ"):
        select_knn_probe(train, labels, torch.ones(2, 2), labels, k_values=[1])


def test_evaluation_rejects_unseen_classes():
    classifier = fit_knn(
        torch.tensor([[0.0], [1.0]]), torch.tensor([0, 1]), k=1
    )
    with pytest.raises(ValueError, match="unseen class"):
        evaluate_knn(classifier, torch.tensor([[0.0]]), torch.tensor([2]))
