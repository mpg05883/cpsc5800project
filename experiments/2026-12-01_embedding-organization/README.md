# Organization of frozen ResNet-50 embeddings

## Objective

Measure whether self-supervised contrastive adaptation improves the
class-aligned organization of the frozen ResNet-50 representation. Compare
the original ImageNet baseline and the SSCL-adapted encoder on EuroSAT RGB
and PathMNIST. Use K-means, Adjusted Rand Index (ARI), and Normalized Mutual
Information (NMI) for quantitative analysis. Use UMAP and t-SNE for
qualitative analysis of the same representations.

## Setup and data protocol

Use a completed [ResNet-50 SSCL run](../2026-11-25_resnet50-sscl/README.md)
for each dataset. The source run discards the projection head and freezes
the encoder weights before saving the raw 2,048-dimensional features.
This experiment reads those features; it does not load encoder weights,
fit another encoder, or download data. The source run supplies the dataset
and split seed. Use the documented partitions in
[datasets.md](../../docs/datasets.md).

| Dataset | Unlabeled clustering fit | Validation | Held-out test | Clusters |
|---|---:|---:|---:|---:|
| EuroSAT RGB | 21,600 | 2,700 | 2,700 | 10 |
| PathMNIST | 89,996 | 10,004 | 7,180 | 9 |

K-means uses the entire unlabeled training partition. The 1% and 10%
label budgets apply to the supervised probes, not this analysis. The
documented class count fixes the number of clusters. No per-image class
targets are passed to K-means. Partial SSCL runs produced by
`--limit-images` are not supported.

## Quantitative analysis

Fit scikit-learn's `KMeans` separately on the two raw feature matrices,
with Euclidean distance, k-means++ initialization, 10 initializations,
and at most 300 iterations. Both representations use the same source
images. There is no additional normalization or fitted preprocessor.
Assign each validation embedding to a fitted centroid. Compare the
assigned cluster IDs with its gold class label using the metrics below.

| Metric | Interpretation |
|---|---|
| ARI | Adjusted agreement of class and cluster partitions; 1 is perfect, random agreement is near 0, negative values are possible |
| NMI | Normalized shared information between class and cluster partitions, from 0 to 1 |

Both metrics are invariant to permutations of the cluster IDs. NMI uses
arithmetic-mean normalization. The default run evaluates the full
validation partition. After the analysis settings are finalized, request
`--evaluate-test` to score the same fitted centroids on the full test
partition. No test labels or embeddings enter centroid fitting or the
qualitative analysis. See [models.md](../../docs/models.md) for the exact
settings.

## Qualitative analysis

Select up to 2,000 validation images uniformly without replacement with
the analysis seed. The same source indices are used for both encoders and
both projection methods. Fit the two-dimensional projections separately
on each sampled feature matrix, without passing class targets. Gold
labels determine the point colors only.

| Method | Settings |
|---|---|
| UMAP | Euclidean distance; 15 neighbors; minimum distance 0.1; random initialization; legacy-compatible layout |
| t-SNE | Euclidean distance; perplexity 30; PCA initialization; automatic learning rate |

The neighbor count and perplexity are reduced if the sample is smaller.
UMAP explicitly uses `compatibility_layout=True` to fix the layout behavior
introduced as a configurable setting in version 0.6.
The analysis seed defaults to the source split seed (normally 42). Each
figure has a baseline panel and an SSCL panel with the same class legend.
Independent projections have arbitrary coordinates, so do not compare
their axis values or interpret the panels as aligned coordinate systems.
Use the plots as qualitative evidence, not as a replacement for ARI/NMI.

## Run

`umap-learn` is a declared dependency installed through `uv sync --locked`.
The metrics and projection tests use generated inputs:

```bash
uv run --locked pytest tests/cpsc5800project/analysis/test_representation.py \
    tests/cpsc5800project/analysis/test_representation_integration.py
```

Run on existing full SSCL embeddings from the repository root:

```bash
EMBEDDING_DIR=experiments/2026-11-25_resnet50-sscl/results/eurosat/RUN_ID
uv run --locked python experiments/2026-12-01_embedding-organization/run.py \
    --embedding-dir "$EMBEDDING_DIR"
```

Repeat with the PathMNIST source directory. The default run fits both
encoders' K-means models and produces both qualitative projections.
`--plot-samples` changes the visualization sample size only. Use
`--projections umap`, `--projections tsne`, or `--projections none` to
restrict the qualitative outputs. `--analysis-seed` changes the analysis
randomness without changing the data split. `--n-init` and `--max-iter`
configure K-means.

On a cluster, submit a CPU job with:

```bash
bash cli/2026-12-01_embedding-organization/submit.sh \
    --embedding-dir "$EMBEDDING_DIR"
```

Supply `--data-root PATH` for a nondefault dataset location. Add
`--evaluate-test` only after finalizing the analysis settings. Add `--real`
only after approval for an online W&B run. By default tracking is disabled.

Success is indicated by `Embedding analysis complete:`, two rows in
`clustering_metrics.csv`, and the requested figures. The Slurm job writes
a `done.done` marker.

## Results format

Outputs go to a new `results/<dataset>/<run-id>/` directory within this
experiment. `--output-dir` can select another new directory. Existing
results and source embeddings are not overwritten.

| File | Contents |
|---|---|
| `config.json` | Source run config, split and analysis seeds, clustering and projection settings, versions, Git revision |
| `clusters/{baseline,sscl}_centroids.pt` | Fitted center tensors, cluster count, seed |
| `clustering_metrics.csv` | ARI/NMI per encoder, counts, K-means inertia and iterations, optional test scores |
| `val_assignments.csv`, optional `test_assignments.csv` | Source image indices, gold class IDs, assigned cluster IDs |
| `projection_indices.json` | Shared validation sample IDs |
| `projection_points.csv` | Method, encoder, image index, gold class ID, 2D coordinates |
| `figures/{umap,tsne}.png` | Side-by-side class-colored projections |
| `summary.json` | Quantitative scores and projection metadata |

The `projection_*` files and figures are written only for requested
methods. Online runs log the quantitative scores and the analysis files
as a W&B `representation-results` artifact. `view_results.ipynb` retrieves
completed run scores and displays the logged qualitative plots.

## Validation and observations

The synthetic tests check the clustering metrics, unlabeled fitting,
source-index alignment, deterministic visualization sampling, projection
coordinates, and the held-out test gate.

Local validation on 2026-12-01 used a temporary uv environment with the
locked scikit-learn 1.9.1, UMAP 0.6.0, NumPy 2.5.4, and Matplotlib
3.11.2, plus the available Python 3.12.7 and PyTorch 2.12.1. All 23 new
tests passed, including actual execution of both projection algorithms.
A CLI smoke check reused the generated EuroSAT-format inputs from the
probe experiments, fitted two K-means models, and produced both
projection figures without reading test embeddings. The broader
available regression suite passed 173 tests, with eight MedMNIST skips
and the existing GQA and W&B exclusions. `uv lock --check --offline`
passed after adding `umap-learn`; no existing package versions changed.

No measured real-data clustering or projection results are claimed.
