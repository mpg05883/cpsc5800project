"""Select L2-regularized logistic regression probes using validation data."""

import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from torch import Tensor

from cpsc5800project.training.probe_metrics import ProbeScore

DEFAULT_C_VALUES = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
DEFAULT_MAX_ITER = 1000


@dataclass(frozen=True)
class ProbeTrial:
    """One regularization candidate fitted on training features only."""

    c: float
    iterations: int
    validation: ProbeScore | None

    @property
    def converged(self) -> bool:
        return self.validation is not None


@dataclass(frozen=True)
class ProbeSelection:
    """The best converged validation candidate and its fitted classifier."""

    classifier: LogisticRegression
    trial: ProbeTrial


def validate_probe_settings(
    c_values: Sequence[float], max_iter: int
) -> tuple[float, ...]:
    """Check the regularization grid and return it in deterministic order."""
    if not c_values or any(not math.isfinite(c) or c <= 0 for c in c_values):
        raise ValueError("C values must be finite and strictly positive.")
    if len(set(c_values)) != len(c_values):
        raise ValueError("C values must be unique.")
    if max_iter <= 0:
        raise ValueError("max_iter must be positive.")
    return tuple(sorted(c_values))


def _arrays(
    features: Tensor, targets: Tensor
) -> tuple[np.ndarray, np.ndarray]:
    """Prepare CPU arrays for the full-batch L-BFGS solver."""
    if (
        features.ndim != 2
        or targets.ndim != 1
        or features.shape[0] != targets.numel()
        or targets.numel() == 0
    ):
        raise ValueError("Expected nonempty [N, D] features and [N] targets.")
    # Convert once per setting, not once for every regularization candidate.
    return (
        features.detach().cpu().double().contiguous().numpy(),
        targets.detach().cpu().numpy(),
    )


def _score(
    classifier: LogisticRegression, features: np.ndarray, targets: np.ndarray
) -> ProbeScore:
    if not np.isin(targets, classifier.classes_).all():
        raise ValueError("Evaluation targets contain an unseen class.")
    correct = int((classifier.predict(features) == targets).sum())
    return ProbeScore(correct=correct, count=len(targets))


def evaluate_linear_probe(
    classifier: LogisticRegression, features: Tensor, targets: Tensor
) -> ProbeScore:
    """Evaluate a fitted classifier without changing it."""
    return _score(classifier, *_arrays(features, targets))


def select_linear_probe(
    train_features: Tensor,
    train_targets: Tensor,
    val_features: Tensor,
    val_targets: Tensor,
    *,
    c_values: Sequence[float] = DEFAULT_C_VALUES,
    max_iter: int = DEFAULT_MAX_ITER,
    on_trial: Callable[[ProbeTrial], None] | None = None,
) -> ProbeSelection:
    """Fit separate L2 probes and select by full-validation accuracy.

    A smaller C means stronger regularization. Use the smaller C on a tie.
    Nonconverged candidates are reported but cannot be selected. The method
    receives no test data and fits no feature extractor or preprocessor.
    """
    grid = validate_probe_settings(c_values, max_iter)
    train_x, train_y = _arrays(train_features, train_targets)
    val_x, val_y = _arrays(val_features, val_targets)
    if train_x.shape[1] != val_x.shape[1]:
        raise ValueError("Training and validation feature dimensions differ.")
    best = None
    best_correct = -1
    for c in grid:
        # L-BFGS with a finite C uses the default L2 penalty, including for
        # multinomial logistic regression. Its intercept is unpenalized.
        classifier = LogisticRegression(C=c, solver="lbfgs", max_iter=max_iter)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            classifier.fit(train_x, train_y)
        converged = True
        for warning in caught:
            if issubclass(warning.category, ConvergenceWarning):
                converged = False
            else:
                warnings.warn_explicit(
                    warning.message,
                    warning.category,
                    warning.filename,
                    warning.lineno,
                )
        validation = _score(classifier, val_x, val_y) if converged else None
        trial = ProbeTrial(c, int(classifier.n_iter_.max()), validation)
        if on_trial is not None:
            on_trial(trial)
        if validation is not None and validation.correct > best_correct:
            best = ProbeSelection(classifier, trial)
            best_correct = validation.correct
    if best is None:
        raise RuntimeError(
            "No linear probe converged. Increase --max-iter or inspect C."
        )
    return best
