"""Classification scores shared by frozen-encoder probes."""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

METRIC_FIELDS = ("accuracy", "macro_f1", "macro_precision", "macro_recall")
SCORE_FIELDS = ("correct", "count", *METRIC_FIELDS)


@dataclass(frozen=True)
class ProbeScore:
    """Top-1 accuracy, macro-averaged classification scores, and counts."""

    correct: int
    count: int
    macro_f1: float
    macro_precision: float
    macro_recall: float

    @property
    def accuracy(self) -> float:
        """Fraction of images whose single predicted class is correct."""
        return self.correct / self.count


def score_predictions(
    targets: np.ndarray, predictions: np.ndarray, classes: np.ndarray
) -> ProbeScore:
    """Score predicted class IDs over the classifier's full class set.

    Each image has equal weight for top-1 accuracy. Macro precision, recall,
    and F1 give each class equal weight. Undefined per-class scores are zero,
    including when a known class is missing from the evaluation partition.
    """
    targets = np.asarray(targets)
    predictions = np.asarray(predictions)
    classes = np.asarray(classes)
    if (
        targets.ndim != 1
        or predictions.shape != targets.shape
        or targets.size == 0
    ):
        raise ValueError("Expected matching nonempty 1D class vectors.")
    if (
        classes.ndim != 1
        or classes.size == 0
        or np.unique(classes).size != classes.size
    ):
        raise ValueError("Expected a nonempty list of unique class IDs.")
    if not np.isin(targets, classes).all():
        raise ValueError("Evaluation targets contain an unseen class.")
    if not np.isin(predictions, classes).all():
        raise ValueError("Predictions contain an unseen class.")

    precision, recall, f1, _ = precision_recall_fscore_support(
        targets,
        predictions,
        labels=classes,
        average="macro",
        zero_division=0,
    )
    return ProbeScore(
        correct=int((predictions == targets).sum()),
        count=int(targets.size),
        macro_f1=float(f1),
        macro_precision=float(precision),
        macro_recall=float(recall),
    )


def score_record(
    score: ProbeScore | None, split: str
) -> dict[str, int | float | None]:
    """Return all split-prefixed score fields, or None for a failed trial."""
    return {
        f"{split}_{field}": getattr(score, field, None)
        for field in SCORE_FIELDS
    }
