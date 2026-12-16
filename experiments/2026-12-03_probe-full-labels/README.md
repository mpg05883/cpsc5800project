# Probes at 1%, 10% and 100% labels

## Objective

Extend the [linear probe](../2026-12-01_linear-probe/README.md) and
[KNN probe](../2026-12-01_knn-probe/README.md) experiments to the full
labeled training set. Compare logistic regression and KNN on frozen
ImageNet ResNet-50 embeddings (baseline) and SSCL-adapted embeddings at
1%, 10%, and 100% labels. The question is whether the SSCL gain shrinks
as labels increase. The hypothesis is in
[the writeup](../../notes/writeups/probe-full-labels.md).

Status: real-data runs complete for both datasets (single seed).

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

## Results

Two online runs on 2026-12-03, both with `--evaluate-test`:

| Dataset | Slurm job | W&B run ID |
|---|---|---|
| EuroSAT RGB | 35628653 | `3bp7i0vt` |
| PathMNIST | 35628654 | `uu5utltr` |

Both runs used split seed 42, label seed 42, scikit-learn 1.9.1 and code
commit `4d31d0a` with `code_dirty: true`. The source SSCL runs (jobs
34779582 and 34799950) used commit `7444e60`, also with `code_dirty: true`.

Each score cell is `baseline / SSCL` in percent.

### EuroSAT RGB

| Variant | Labels | Val accuracy | Test accuracy | Val macro-F1 | Test macro-F1 |
|---|---:|---:|---:|---:|---:|
| `logreg-raw` | 1% | 88.93 / 92.11 | 88.11 / 91.15 | 88.63 / 92.01 | 87.73 / 90.88 |
| `logreg-raw` | 10% | 94.63 / 95.81 | 93.70 / 95.37 | 94.41 / 95.69 | 93.54 / 95.31 |
| `logreg-raw` | 100% | 96.85 / 97.41 | 96.48 / 97.74 | 96.69 / 97.32 | 96.36 / 97.69 |
| `logreg-scaled` | 1% | 87.48 / 91.48 | 87.00 / 90.41 | 86.91 / 91.21 | 86.49 / 90.03 |
| `logreg-scaled` | 10% | 94.00 / 95.96 | 93.33 / 95.52 | 93.81 / 95.85 | 93.14 / 95.39 |
| `logreg-scaled` | 100% | 96.15 / 97.19 | 96.00 / 97.70 | 95.97 / 97.09 | 95.85 / 97.65 |
| `knn-euclidean` | 1% | 78.56 / 87.19 | 78.63 / 86.30 | 76.96 / 86.51 | 77.00 / 85.64 |
| `knn-euclidean` | 10% | 88.33 / 94.04 | 87.67 / 93.59 | 87.75 / 93.83 | 86.74 / 93.36 |
| `knn-euclidean` | 100% | 93.11 / 96.37 | 93.04 / 95.81 | 92.71 / 96.25 | 92.65 / 95.68 |
| `knn-cosine` | 1% | 80.15 / 89.33 | 80.44 / 88.30 | 78.52 / 88.88 | 78.92 / 87.70 |
| `knn-cosine` | 10% | 88.93 / 94.41 | 88.26 / 93.30 | 88.23 / 94.24 | 87.29 / 93.07 |
| `knn-cosine` | 100% | 93.22 / 96.30 | 93.15 / 96.30 | 92.76 / 96.15 | 92.70 / 96.20 |

### PathMNIST

| Variant | Labels | Val accuracy | Test accuracy | Val macro-F1 | Test macro-F1 |
|---|---:|---:|---:|---:|---:|
| `logreg-raw` | 1% | 90.54 / 97.40 | 89.43 / 90.33 | 90.65 / 97.37 | 85.12 / 86.58 |
| `logreg-raw` | 10% | 93.90 / 98.69 | 90.10 / 92.08 | 93.97 / 98.69 | 86.35 / 88.85 |
| `logreg-raw` | 100% | 95.98 / 99.55 | 90.77 / 92.79 | 96.05 / 99.55 | 87.26 / 90.62 |
| `logreg-scaled` | 1% | 89.46 / 97.51 | 89.09 / 90.46 | 89.64 / 97.49 | 84.90 / 86.66 |
| `logreg-scaled` | 10% | 93.55 / 98.74 | 90.26 / 91.73 | 93.63 / 98.74 | 86.50 / 88.91 |
| `logreg-scaled` | 100% | 95.68 / 99.45 | 91.04 / 92.56 | 95.73 / 99.44 | 87.57 / 90.18 |
| `knn-euclidean` | 1% | 83.44 / 96.85 | 81.04 / 85.36 | 83.65 / 96.82 | 75.24 / 80.55 |
| `knn-euclidean` | 10% | 91.03 / 98.66 | 85.79 / 87.73 | 91.15 / 98.66 | 81.32 / 83.65 |
| `knn-euclidean` | 100% | 94.51 / 99.43 | 87.41 / 89.33 | 94.56 / 99.43 | 83.20 / 86.25 |
| `knn-cosine` | 1% | 84.15 / 97.11 | 80.77 / 87.10 | 84.30 / 97.08 | 75.01 / 83.01 |
| `knn-cosine` | 10% | 91.38 / 98.76 | 85.89 / 88.58 | 91.47 / 98.75 | 81.15 / 85.09 |
| `knn-cosine` | 100% | 94.66 / 99.42 | 87.91 / 90.07 | 94.72 / 99.42 | 83.70 / 86.89 |

## Observations

These results come from a single seed. Treat them as preliminary.

- SSCL scores higher than the baseline in all 24 comparisons (dataset,
  variant and label fraction), on both validation and test accuracy.
- EuroSAT: the SSCL test accuracy gain shrinks as labels increase, for all
  four variants. This is consistent with the hypothesis.
- PathMNIST: the test gain shrinks for KNN but not for logistic regression
  (`logreg-raw`: 0.91, 1.98 and 2.02 points at 1%, 10% and 100%).
- PathMNIST validation scores are much higher than test scores. For SSCL
  `logreg-raw` at 100%, accuracy is 99.55 on validation and 92.79 on test.
  A likely cause, not checked here, is that the official test images come
  from a different clinical center.
- PathMNIST has a domain shift between train/val and test.
  `analyze_domain_shift.py` (Slurm job 36444645) compared the images. The
  mean RGB values are close (train 0.741, 0.533, 0.706; test 0.727, 0.535,
  0.709). The pixel intensity histograms are not: train and val overlap
  almost exactly, while test has sharp spikes at fixed intensities and a
  rise at 1.0 in blue. For `logreg-raw` at 100% labels, per-class recall
  from validation to test falls most for `cancer-associated stroma`
  (baseline 0.907 to 0.591, SSCL 0.987 to 0.513). SSCL also falls on
  `normal colon mucosa` (0.997 to 0.833) and `mucus` (0.994 to 0.918).
  The histograms fit a different stain, scanner or image processing for
  the test images. This cause is not confirmed. Results are in
  `results/domain-shift/pathmnist/36444645/` and in W&B run
  `dsblu8my` (`upload_domain_shift.py`).
- Logistic regression scores higher than KNN on test accuracy for each
  dataset, label fraction and encoder.
- Feature scaling does not change which encoder scores higher.
- Two PathMNIST fits did not converge in 1,000 iterations (`logreg-raw`,
  baseline, 100% labels, `C` = 100 and 1000). They were not selected.
- Test scores have been inspected. Choose any further label fractions or
  settings from validation scores only.

The score tables above come from `selected_probe` records in W&B.
`view_results.ipynb` retrieves the same runs.

Local validation on 2026-12-03 on generated features: the 10 new tests
passed (4 scaler tests and 6 runner tests, covering both datasets, all four
variants, three fractions, and the test-evaluation opt-in).
