# Probes at 1%, 10% and 100% labels

## Objective

Extend the [linear probe](../2026-12-01_linear-probe/README.md) and
[KNN probe](../2026-12-01_knn-probe/README.md) experiments to the full
labeled training set. Compare logistic regression and KNN on frozen
ImageNet ResNet-50 embeddings (baseline) and SSCL-adapted embeddings at
1%, 10%, and 100% labels. The question is whether the SSCL gain shrinks
as labels increase. The hypothesis is in
[the writeup](../../notes/writeups/probe-full-labels.md).

Status: implemented and tested on generated features. No real-data run yet.

## Setup

Use a completed
[ResNet-50 SSCL run](../2026-11-25_resnet50-sscl/README.md) for each
dataset. This experiment reads the saved 2,048-dimensional features. It does
not load encoder weights or download data. Splits and label sampling follow
[datasets.md](../../docs/datasets.md). Both encoders share the same labeled
indices. The split seed and label seed are 42.

| Dataset | 1% labeled | 10% labeled | 100% labeled | Validation | Test |
|---|---:|---:|---:|---:|---:|
| EuroSAT RGB | 216 | 2,160 | 21,600 | 2,700 | 2,700 |
| PathMNIST | 900 | 9,000 | 89,996 | 10,004 | 7,180 |

`DatasetSplits.labeled_train(1.0)` is valid (fractions in (0, 1] are
accepted) and returns the full training partition.

## Design

Each dataset has 24 cells: 2 encoders × 2 probes × 3 fractions. Tune
within each cell on the validation split only.

| Probe | Search | Variant |
|---|---|---|
| Logistic regression (L2, L-BFGS) | `C` in 0.001, 0.01, 0.1, 1, 10, 100, 1000 | Run with and without `StandardScaler` |
| KNN (uniform vote, brute force) | `k` in 1, 3, 5, 7, 11, 15, 31 | Euclidean and cosine distance |

- `StandardScaler` is fitted on the labeled training subset of that cell.
  Apply the same scaler to validation and test features.
- Select by validation top-1 accuracy. Break ties with the smaller `C` or `k`.
  Do not select nonconverged logistic regression fits.
- Report top-1 accuracy, macro-F1, macro precision, and macro recall. See
  [the metric definitions](../../docs/models.md#downstream-classification-metrics).
- Read test features only with `--evaluate-test`, after the search is final.
  Never refit on validation labels.

## Implementation

- `run.py` fits all four variants in one run, reusing `select_linear_probe`
  and `select_knn_probe` from `src/cpsc5800project/training/`.
- `src/cpsc5800project/training/scaling.py` adds `fit_standardizer`. It
  matches scikit-learn's `StandardScaler` (population standard deviation).
  A zero-variance feature keeps a scale of one.
- `--fractions` defaults to `0.01 0.1 1.0`. Other fractions in (0, 1] work
  without code changes, for the follow-up in the writeup.
- `--variants` selects a subset of `logreg-raw`, `logreg-scaled`,
  `knn-euclidean` and `knn-cosine` (default: all four).
- Existing experiments are unchanged. scikit-learn is already pinned in
  `uv.lock`, so no dependency changed.

## Run

Run from the repository root. The generated-feature tests need no real
images, weights, GPU or W&B access:

```bash
uv run --locked pytest tests/cpsc5800project/training/test_scaling.py \
    tests/cpsc5800project/training/test_probe_full_labels_integration.py
```

For real data, set `EMBEDDING_DIR` to a completed SSCL run directory and
repeat for EuroSAT and PathMNIST:

```bash
EMBEDDING_DIR=experiments/2026-11-25_resnet50-sscl/results/eurosat/RUN_ID
uv run --locked python experiments/2026-12-03_probe-full-labels/run.py \
    --embedding-dir "$EMBEDDING_DIR"
```

On a cluster, submit a CPU job (4 CPUs, 32 GB, 12 h limit):

```bash
bash cli/2026-12-03_probe-full-labels/submit.sh --embedding-dir "$EMBEDDING_DIR"
```

Each dataset has 168 candidate fits with the default grids (4 variants × 3
fractions × 2 encoders × 7 values). The 100% PathMNIST fits are the slowest:
89,996 rows of 2,048 features. Check the log time of the first fits before
planning more runs. Add `--evaluate-test` only for final evaluation. Add
`--real` only after approval for an online W&B run.

Success is indicated by `Probes complete:`, a `summary.json` file with 24
probes, and a `done.done` marker from the Slurm job.

## Results format

Results go to a new `results/<dataset>/<run-id>/` directory. The runner
does not overwrite existing results or write to `data/`.

| File | Contents |
|---|---|
| `config.json` | Arguments, seeds, class order, source config, scikit-learn version, Git revision |
| `labeled_indices.json` | Source indices per fraction (`1%`, `10%`, `100%`), shared by both encoders |
| `validation_trials.csv` | One row per candidate: variant, encoder, fraction, `param` (`c` or `k`), value, convergence, validation scores |
| `probes/{variant}_{encoder}_{pct}pct.pt` | Logistic regression: weight, bias, classes, `C`. KNN: source indices, `k`, metric |
| `summary.json` | The 24 selected probes with validation and optional test scores |

Scaled probes also store `scaler_mean` and `scaler_std`. KNN checkpoints
hold source indices instead of reference features, to avoid copying up to
737 MB per file. Rebuild the references from the SSCL embedding files with
these indices.

## Observations

Local validation on 2026-12-03: the 10 new tests passed (4 scaler tests and
6 runner tests, covering both datasets, all four variants, three fractions,
and the test-evaluation opt-in). No real-data run exists. No measured result
is claimed.
