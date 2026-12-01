"""Measure class-aligned clustering and project frozen image features."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from textwrap import fill

import numpy as np
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from torch import Tensor

ENCODERS = ("baseline", "sscl")
PROJECTIONS = ("umap", "tsne")
DEFAULT_N_INIT = 10
DEFAULT_MAX_ITER = 300
DEFAULT_PLOT_SAMPLES = 2000


@dataclass(frozen=True)
class ClusterScore:
    """Agreement of cluster assignments with held-out class targets."""

    ari: float
    nmi: float
    count: int


@dataclass(frozen=True)
class ClusterEvaluation:
    """Predicted cluster IDs and their gold-label agreement scores."""

    assignments: np.ndarray
    score: ClusterScore


def _feature_array(features: Tensor) -> np.ndarray:
    """Use raw CPU float32 features without fitting a preprocessor."""
    if features.ndim != 2 or not all(features.shape):
        raise ValueError("Expected nonempty [N, D] features.")
    return features.detach().cpu().float().contiguous().numpy()


def fit_kmeans(
    features: Tensor,
    *,
    n_clusters: int,
    seed: int = 42,
    n_init: int = DEFAULT_N_INIT,
    max_iter: int = DEFAULT_MAX_ITER,
) -> KMeans:
    """Fit centers on unlabeled training embeddings only."""
    array = _feature_array(features)
    if not 2 <= n_clusters <= len(array):
        raise ValueError("n_clusters must be between 2 and the sample count.")
    if n_init <= 0 or max_iter <= 0:
        raise ValueError("n_init and max_iter must be positive.")
    return KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=n_init,
        max_iter=max_iter,
        algorithm="lloyd",
        random_state=seed,
        copy_x=True,
    ).fit(array)


def score_clusters(
    targets: np.ndarray, assignments: np.ndarray
) -> ClusterScore:
    """Compute permutation-invariant ARI and arithmetic-mean NMI."""
    targets = np.asarray(targets)
    assignments = np.asarray(assignments)
    if (
        targets.ndim != 1
        or assignments.shape != targets.shape
        or not targets.size
    ):
        raise ValueError("Expected matching nonempty 1D label vectors.")
    return ClusterScore(
        ari=float(adjusted_rand_score(targets, assignments)),
        nmi=float(
            normalized_mutual_info_score(
                targets, assignments, average_method="arithmetic"
            )
        ),
        count=int(targets.size),
    )


def evaluate_kmeans(
    model: KMeans, features: Tensor, targets: Tensor
) -> ClusterEvaluation:
    """Assign held-out features to fitted centers; never refit the model."""
    assignments = model.predict(_feature_array(features))
    score = score_clusters(targets.detach().cpu().numpy(), assignments)
    return ClusterEvaluation(assignments, score)


def sample_projection_rows(
    count: int, sample_count: int, *, seed: int = 42
) -> np.ndarray:
    """Choose the same unlabeled validation rows for every projection."""
    if min(count, sample_count) < 3:
        raise ValueError("Projection sampling requires at least three images.")
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(count, min(count, sample_count), replace=False))


def projection_settings(method: str, count: int, *, seed: int) -> dict:
    """Return fixed projection settings appropriate for the sample size."""
    if method not in PROJECTIONS:
        raise ValueError(f"Projection must be one of {PROJECTIONS}.")
    if count < 3:
        raise ValueError("Projection requires at least three images.")
    common = {"n_components": 2, "metric": "euclidean", "random_state": seed}
    if method == "umap":
        return {
            **common,
            "n_neighbors": min(15, count - 1),
            "min_dist": 0.1,
            "init": "random",
            "n_jobs": 1,
            "compatibility_layout": True,
        }
    return {
        **common,
        "perplexity": min(30.0, float(count - 1)),
        "init": "pca",
        "learning_rate": "auto",
    }


def require_umap():
    """Import UMAP only when a UMAP projection is requested."""
    try:
        from umap import UMAP
    except ModuleNotFoundError as error:
        if error.name != "umap":
            raise
        raise RuntimeError(
            "UMAP requires umap-learn. Install the locked environment."
        ) from error
    return UMAP


def project_embeddings(
    features: Tensor, method: str, *, seed: int = 42
) -> np.ndarray:
    """Fit a two-dimensional unsupervised projection without class labels."""
    array = _feature_array(features)
    settings = projection_settings(method, len(array), seed=seed)
    estimator = require_umap() if method == "umap" else TSNE
    coordinates = estimator(**settings).fit_transform(array)
    if (
        coordinates.shape != (len(array), 2)
        or not np.isfinite(coordinates).all()
    ):
        raise ValueError(f"Invalid {method} projection coordinates.")
    return coordinates


def save_projection_plot(
    coordinates: Mapping[str, np.ndarray],
    targets: Sequence[int],
    classes: Sequence[str],
    *,
    method: str,
    dataset: str,
    path: Path,
) -> None:
    """Plot each encoder with shared class colors and independent axes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    targets = np.asarray(targets)
    if targets.ndim != 1 or not np.isin(targets, range(len(classes))).all():
        raise ValueError("Plot targets must match the class-ID order.")
    if set(coordinates) != set(ENCODERS) or any(
        values.shape != (len(targets), 2) for values in coordinates.values()
    ):
        raise ValueError("Expected paired 2D coordinates for each target.")

    colors = plt.get_cmap("tab10" if len(classes) <= 10 else "tab20")
    titles = {"baseline": "ImageNet baseline", "sscl": "SSCL adapted"}
    method_name = "UMAP" if method == "umap" else "t-SNE"
    fig, axes = plt.subplots(1, 2, figsize=(11, 6))
    try:
        for encoder, axis in zip(ENCODERS, axes, strict=True):
            points = coordinates[encoder]
            for class_id, class_name in enumerate(classes):
                mask = targets == class_id
                axis.scatter(
                    points[mask, 0],
                    points[mask, 1],
                    s=9,
                    alpha=0.75,
                    linewidths=0,
                    color=colors(class_id),
                    label=fill(class_name, width=26),
                )
            axis.set_title(titles[encoder])
            axis.set_xticks([])
            axis.set_yticks([])
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=3,
            fontsize=8,
            frameon=False,
        )
        fig.suptitle(f"{dataset}: {method_name} validation embeddings")
        fig.tight_layout(rect=(0, 0.21, 1, 0.94))
        fig.savefig(path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
