"""Verify unsupervised clustering, projection settings, and plots."""

import numpy as np
import pytest
import torch
from PIL import Image

from cpsc5800project.analysis import representation
from cpsc5800project.analysis.representation import (
    evaluate_kmeans,
    fit_kmeans,
    project_embeddings,
    projection_settings,
    sample_projection_rows,
    save_projection_plot,
    score_clusters,
)


def test_fits_unlabeled_centers_and_scores_held_out_images(monkeypatch):
    train = torch.tensor([[0.0, 0.0], [0.2, 0.1], [10.0, 10.0], [10.2, 10.1]])
    before = train.clone()
    original_fit = representation.KMeans.fit
    fitted = []

    def check_fit(model, features, *args, **kwargs):
        assert not args and not kwargs
        np.testing.assert_array_equal(features, train.numpy())
        fitted.append(len(features))
        return original_fit(model, features)

    monkeypatch.setattr(representation.KMeans, "fit", check_fit)
    model = fit_kmeans(train, n_clusters=2, seed=17, n_init=2)
    centers = model.cluster_centers_.copy()
    result = evaluate_kmeans(
        model, torch.tensor([[0.1, 0.2], [10.1, 10.2]]), torch.tensor([0, 1])
    )
    assert result.score.ari == result.score.nmi == 1.0
    assert result.score.count == 2
    assert result.assignments[0] != result.assignments[1]
    assert fitted == [4]
    assert torch.equal(train, before)
    np.testing.assert_array_equal(model.cluster_centers_, centers)


def test_scores_are_invariant_to_cluster_id_permutations():
    targets = np.array([0, 0, 1, 1, 2, 2])
    assignments = np.array([8, 8, 4, 4, 9, 9])
    score = score_clusters(targets, assignments)
    assert score.ari == score.nmi == 1.0
    assert score.count == 6


def test_ari_can_be_negative_and_nmi_can_be_zero():
    score = score_clusters(np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]))
    assert score.ari == pytest.approx(-0.5)
    assert score.nmi == pytest.approx(0.0)


@pytest.mark.parametrize(
    "targets,assignments", [([], []), ([0, 1], [0]), ([[0]], [[1]])]
)
def test_rejects_invalid_cluster_label_vectors(targets, assignments):
    with pytest.raises(ValueError, match="label vectors"):
        score_clusters(targets, assignments)


@pytest.mark.parametrize("n_clusters", [1, 5])
def test_rejects_invalid_cluster_count(n_clusters):
    with pytest.raises(ValueError, match="n_clusters"):
        fit_kmeans(torch.ones(4, 2), n_clusters=n_clusters)


@pytest.mark.parametrize("n_init,max_iter", [(0, 10), (1, 0)])
def test_rejects_nonpositive_fit_limits(n_init, max_iter):
    with pytest.raises(ValueError, match="must be positive"):
        fit_kmeans(
            torch.ones(4, 2), n_clusters=2, n_init=n_init, max_iter=max_iter
        )


def test_rejects_empty_or_nonmatrix_features():
    for features in (torch.empty(0, 2), torch.ones(4)):
        with pytest.raises(ValueError, match="nonempty"):
            fit_kmeans(features, n_clusters=2)


def test_projection_sampling_is_shared_reproducible_and_bounded():
    rows = sample_projection_rows(100, 20, seed=17)
    assert len(rows) == len(set(rows)) == 20
    assert rows.tolist() == sorted(rows.tolist())
    np.testing.assert_array_equal(
        rows, sample_projection_rows(100, 20, seed=17)
    )
    assert not np.array_equal(rows, sample_projection_rows(100, 20, seed=18))
    assert sample_projection_rows(5, 20).tolist() == list(range(5))


def test_projection_settings_bound_neighborhood_sizes():
    assert projection_settings("umap", 100, seed=17)["n_neighbors"] == 15
    assert projection_settings("umap", 100, seed=17)["compatibility_layout"]
    assert projection_settings("umap", 5, seed=17)["n_neighbors"] == 4
    assert projection_settings("tsne", 100, seed=17)["perplexity"] == 30
    assert projection_settings("tsne", 5, seed=17)["perplexity"] == 4
    with pytest.raises(ValueError, match="at least three"):
        sample_projection_rows(2, 20)
    with pytest.raises(ValueError, match="at least three"):
        projection_settings("umap", 2, seed=42)
    with pytest.raises(ValueError, match="Projection must be"):
        projection_settings("invalid", 10, seed=42)


@pytest.mark.parametrize("method", ["umap", "tsne"])
def test_projection_fit_receives_only_features(monkeypatch, method):
    features = torch.arange(18, dtype=torch.float32).reshape(6, 3)

    class FakeProjection:
        def __init__(self, **settings):
            assert settings == projection_settings(method, 6, seed=9)

        def fit_transform(self, data, *args, **kwargs):
            assert not args and not kwargs
            np.testing.assert_array_equal(data, features.numpy())
            return data[:, :2]

    if method == "umap":
        monkeypatch.setattr(
            representation, "require_umap", lambda: FakeProjection
        )
    else:
        monkeypatch.setattr(representation, "TSNE", FakeProjection)
    result = project_embeddings(features, method, seed=9)
    np.testing.assert_array_equal(result, features.numpy()[:, :2])


@pytest.mark.parametrize("method", ["umap", "tsne"])
def test_actual_projection_produces_finite_two_dimensional_points(method):
    if method == "umap":
        pytest.importorskip("umap")
    generator = torch.Generator().manual_seed(17)
    features = torch.randn(24, 3, generator=generator)
    features[12:] += 5
    points = project_embeddings(features, method, seed=17)
    assert points.shape == (24, 2)
    assert np.isfinite(points).all()
    repeated = project_embeddings(features, method, seed=17)
    np.testing.assert_allclose(points, repeated, rtol=1e-5, atol=1e-5)


def test_saves_paired_projection_png(tmp_path):
    points = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    path = tmp_path / "tsne.png"
    save_projection_plot(
        {"baseline": points, "sscl": points + 1},
        [0, 1, 1],
        ["class zero", "class one"],
        method="tsne",
        dataset="synthetic",
        path=path,
    )
    with Image.open(path) as figure:
        assert figure.format == "PNG"
        assert figure.width > figure.height
