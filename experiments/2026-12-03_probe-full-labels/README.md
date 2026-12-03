# Probes at 1%, 10% and 100% labels

## Objective

Extend the [linear probe](../2026-12-01_linear-probe/README.md) and
[KNN probe](../2026-12-01_knn-probe/README.md) experiments to the full
labeled training set. Compare logistic regression and KNN on frozen
ImageNet ResNet-50 embeddings (baseline) and SSCL-adapted embeddings at
1%, 10%, and 100% labels. The question is whether the SSCL gain shrinks
as labels increase. The hypothesis is in
[the writeup](../../notes/writeups/probe-full-labels.md).

Status: planned. No code in this experiment exists yet.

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

## Implementation plan (not done)

1. Add `100%` to `FRACTIONS` in each probe runner. Prefer a `--fractions`
   argument with default `0.01 0.10 1.0`. Keep the existing experiments
   unchanged. Add a new `run.py` here that reuses `select_linear_probe` and
   `select_knn_probe` from `src/cpsc5800project/training/`.
2. Add a scaler option to the logistic regression path. Put reusable code
   in `src/cpsc5800project/training/` and add tests that mirror
   `tests/cpsc5800project/training/`.
3. Add `cli/2026-12-03_probe-full-labels/` with a CPU `submit.sh` and
   `run.sh` that source `cli/utils/utils.sh`.
4. Add `view_results.ipynb`. Pull runs from W&B and plot accuracy against
   label fraction.
5. Run with synthetic features first, then real embeddings. The 100%
   logistic regression fits are the slowest step. Check the time of one
   PathMNIST fit before submitting the full job.

No new dependency is needed. scikit-learn is already pinned in `uv.lock`.

## Run

Not implemented. The planned commands follow the existing experiments:

```bash
EMBEDDING_DIR=experiments/2026-11-25_resnet50-sscl/results/eurosat/RUN_ID
uv run --locked python experiments/2026-12-03_probe-full-labels/run.py \
    --embedding-dir "$EMBEDDING_DIR"
```

Use `--real` only after approval for an online W&B run.

## Results format

Results go to a new `results/<dataset>/<run-id>/` directory. The runner
does not overwrite existing results. The planned files match the linear
probe: `config.json`, `labeled_indices.json`, `validation_trials.csv`,
`probes/`, and `summary.json`. The `config.json` file records the source
embedding run ID, seeds, and Git commit.

## Observations

None yet. No measured result is claimed.
