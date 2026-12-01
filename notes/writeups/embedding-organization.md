# Organization of frozen encoder embeddings

## Hypothesis

Self-supervised contrastive adaptation produces embeddings with stronger
class-aligned cluster structure than the supervised ImageNet baseline.
This analysis complements the downstream linear and KNN probes without
using the scarce-label budgets to fit a classifier.

## Comparison

- Scientific variable: the encoder (frozen ImageNet baseline or frozen
  SSCL-adapted ResNet-50), compared separately for each dataset.
- Use the raw 2,048-dimensional embeddings from the same completed SSCL
  run used by the classification experiments.
- Fit K-means independently on each encoder's full training partition.
  Set the number of clusters to the documented class count (10 for
  EuroSAT, 9 for PathMNIST). Do not pass class targets to the estimator.
- Fixed clustering settings: Euclidean distance, k-means++ initialization,
  10 initializations, at most 300 iterations, and the source split seed
  unless a separate analysis seed is specified.
- Score the fitted centers on the full validation partition using ARI
  and NMI. Reserve test scoring for an explicit final-evaluation request.

Follow the existing partitions in [datasets.md](../../docs/datasets.md).
There are no 1% or 10% variants of K-means fitting: all training features
are available without labels. Use gold labels only to score agreement
between cluster assignments and classes.

## Qualitative analysis

Select up to 2,000 validation images without replacement using the
analysis seed. Use the same source indices for both encoders and both
projection methods. Fit two-dimensional UMAP and t-SNE independently
for each encoder, without class targets. Use gold labels only for point
colors and the class legend. Keep the test set out of the projections.

Use Euclidean distance, UMAP with 15 neighbors, minimum distance 0.1 and
the legacy-compatible layout, and t-SNE with perplexity 30. Limit
neighborhood sizes to the available sample count. Independent
projections have arbitrary axes and must not
be interpreted as aligned coordinate systems.

## Outputs and success criteria

Record ARI and arithmetic-mean NMI for each encoder and evaluation split,
K-means settings and centers, the per-image cluster assignments, sampled
source indices, two-dimensional coordinates, and side-by-side class-colored
plots. Higher validation scores and clearer class grouping for SSCL would
support the hypothesis. A single qualitative plot alone is not evidence
of a performance improvement. Compare quantitative results across seeds
before making a general conclusion.

## Implementation scope

Use scikit-learn for clustering, scores, and t-SNE, and `umap-learn` for
UMAP. The user approved adding `umap-learn` through uv. Reuse existing
paired embeddings; do not train or load encoder weights and do not modify
dataset files. Run a small generated-feature check before any real run.
