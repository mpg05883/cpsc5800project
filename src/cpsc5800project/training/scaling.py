"""Standardize frozen features using statistics from training data only."""

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class Standardizer:
    """Per-feature mean and standard deviation fitted on training rows."""

    mean: Tensor
    std: Tensor

    def transform(self, features: Tensor) -> Tensor:
        """Return float32 features with zero mean and unit variance.

        A feature with zero training variance keeps a scale of one, so it
        becomes constant zero instead of dividing by zero.
        """
        if features.ndim != 2 or features.shape[1] != self.mean.numel():
            raise ValueError("Feature dimension does not match the scaler.")
        return (features.float() - self.mean) / self.std


def fit_standardizer(features: Tensor) -> Standardizer:
    """Fit the scaler on labeled training features only.

    Use the population standard deviation, as scikit-learn's
    ``StandardScaler`` does. Never pass validation or test rows here.
    """
    if features.ndim != 2 or features.shape[0] == 0:
        raise ValueError("Expected nonempty [N, D] features.")
    features = features.detach().cpu().double()
    mean = features.mean(dim=0)
    std = features.std(dim=0, unbiased=False)
    std = std.masked_fill(std == 0, 1.0)
    return Standardizer(mean.float(), std.float())
