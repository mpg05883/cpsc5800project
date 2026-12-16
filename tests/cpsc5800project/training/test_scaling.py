"""Check that the standardizer matches scikit-learn and uses train rows."""

import numpy as np
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from cpsc5800project.training.scaling import fit_standardizer


def test_matches_sklearn_standard_scaler():
    generator = torch.Generator().manual_seed(0)
    train = torch.randn(50, 8, generator=generator) * 3 + 2
    other = torch.randn(10, 8, generator=generator)
    scaler = StandardScaler().fit(train.numpy())
    standardizer = fit_standardizer(train)
    np.testing.assert_allclose(
        standardizer.transform(other).numpy(),
        scaler.transform(other.numpy()),
        rtol=1e-4,
        atol=1e-5,
    )


def test_statistics_come_only_from_fitted_rows():
    train = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
    standardizer = fit_standardizer(train)
    transformed = standardizer.transform(torch.tensor([[1.0, 2.0]]))
    assert torch.equal(transformed, torch.zeros(1, 2))
    assert torch.equal(standardizer.mean, torch.tensor([1.0, 2.0]))


def test_constant_feature_becomes_zero_not_nan():
    train = torch.tensor([[5.0, 1.0], [5.0, 3.0]])
    transformed = fit_standardizer(train).transform(train)
    assert torch.isfinite(transformed).all()
    assert torch.equal(transformed[:, 0], torch.zeros(2))


def test_rejects_bad_shapes():
    with pytest.raises(ValueError):
        fit_standardizer(torch.zeros(0, 4))
    standardizer = fit_standardizer(torch.randn(3, 4))
    with pytest.raises(ValueError):
        standardizer.transform(torch.zeros(2, 5))
