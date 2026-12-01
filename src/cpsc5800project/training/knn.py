"""Fit and select K-nearest-neighbor classifiers on frozen features."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from torch import Tensor

from cpsc5800project.training.probe_metrics import ProbeScore

DEFAULT_K_VALUES = (1, 3, 5, 7, 11, 15, 31)
DEFAULT_METRIC = "euclidean"
METRICS = ("euclidean", "cosine")


@dataclass(frozen=True)
class KNNTrial:
    """One number of neighbors and its validation score."""

    k: int
    validation: ProbeScore


@dataclass(frozen=True)
class KNNSelection:
    """A validation-selected classifier with its reference set."""

    classifier: KNeighborsClassifier
    trial: KNNTrial


def validate_knn_settings(
    k_values: Sequence[int],
    metric: str = DEFAULT_METRIC,
    *,
    train_count: int | None = None,
) -> tuple[int, ...]:
    """Validate and sort the candidate neighbor counts."""
    if not k_values or any(
        isinstance(k, bool) or not isinstance(k, Integral) or k <= 0
        for k in k_values
    ):
        raise ValueError("k values must be positive integers.")
    if len(set(k_values)) != len(k_values):
        raise ValueError("k values must be unique.")
    if metric not in METRICS:
        raise ValueError(f"Distance metric must be one of {METRICS}.")
    grid = tuple(sorted(int(k) for k in k_values))
    if train_count is not None and grid[-1] > train_count:
        raise ValueError(
            f"k={grid[-1]} exceeds the {train_count} labeled training images."
        )
    return grid


def _arrays(
    features: Tensor, targets: Tensor
) -> tuple[np.ndarray, np.ndarray]:
    """Prepare CPU feature and target arrays without fitting a scaler."""
    if (
        features.ndim != 2
        or targets.ndim != 1
        or features.shape[0] != targets.numel()
        or targets.numel() == 0
    ):
        raise ValueError("Expected nonempty [N, D] features and [N] targets.")
    return (
        features.detach().cpu().float().contiguous().numpy(),
        targets.detach().cpu().numpy(),
    )


def _fit(
    features: np.ndarray, targets: np.ndarray, k: int, metric: str
) -> KNeighborsClassifier:
    # Brute-force search suits the high-dimensional encoder features.
    return KNeighborsClassifier(
        n_neighbors=k, metric=metric, weights="uniform", algorithm="brute"
    ).fit(features, targets)


def fit_knn(
    features: Tensor,
    targets: Tensor,
    *,
    k: int,
    metric: str = DEFAULT_METRIC,
) -> KNeighborsClassifier:
    """Store the labeled training references, without changing features."""
    validate_knn_settings((k,), metric, train_count=targets.numel())
    return _fit(*_arrays(features, targets), k, metric)


def _score(
    classifier: KNeighborsClassifier,
    features: np.ndarray,
    targets: np.ndarray,
) -> ProbeScore:
    if not np.isin(targets, classifier.classes_).all():
        raise ValueError("Evaluation targets contain an unseen class.")
    correct = int((classifier.predict(features) == targets).sum())
    return ProbeScore(correct, len(targets))


def evaluate_knn(
    classifier: KNeighborsClassifier, features: Tensor, targets: Tensor
) -> ProbeScore:
    """Score a fitted reference set without fitting on evaluation data."""
    return _score(classifier, *_arrays(features, targets))


def select_knn_probe(
    train_features: Tensor,
    train_targets: Tensor,
    val_features: Tensor,
    val_targets: Tensor,
    *,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    metric: str = DEFAULT_METRIC,
    on_trial: Callable[[KNNTrial], None] | None = None,
) -> KNNSelection:
    """Select k on validation accuracy using training references only.

    Every candidate uses the same reference set. The smaller k wins an
    accuracy tie. No test data or encoder parameters enter this function.
    """
    train_x, train_y = _arrays(train_features, train_targets)
    val_x, val_y = _arrays(val_features, val_targets)
    if train_x.shape[1] != val_x.shape[1]:
        raise ValueError("Training and validation feature dimensions differ.")
    grid = validate_knn_settings(k_values, metric, train_count=len(train_y))
    best = None
    for k in grid:
        classifier = _fit(train_x, train_y, k, metric)
        trial = KNNTrial(k, _score(classifier, val_x, val_y))
        if on_trial is not None:
            on_trial(trial)
        if best is None or (
            trial.validation.correct > best.trial.validation.correct
        ):
            best = KNNSelection(classifier, trial)
    return best
