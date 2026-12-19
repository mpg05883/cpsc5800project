# Multi-seed rerun of the SSCL and downstream experiments

## Objective

Rerun five experiments on seeds 43, 44, 45 and 46, so that each result can
be reported over five seeds (with the original seed 42). The Dec 3 probes
contain the Dec 1 linear probe (`logreg-raw`) and KNN probe
(`knn-euclidean`) at 1% and 10% labels, so those two experiments are not run
separately. Their results come from the Dec 3 runs. Embedding organization
had no tracked seed 42 runs, so this experiment also runs it at seed 42, on the embeddings of the original SSCL jobs (34779582 for
EuroSAT, 34799950 for PathMNIST):

- [ResNet-50 SSCL](../2026-11-25_resnet50-sscl/README.md)
- [Linear probe](../2026-12-01_linear-probe/README.md)
- [KNN probe](../2026-12-01_knn-probe/README.md)
- [Embedding organization](../2026-12-01_embedding-organization/README.md)
- [Probes at 1%, 10% and 100% labels](../2026-12-03_probe-full-labels/README.md)

Status: SSCL and the probes at all label fractions are finished for seeds
43-46. Embedding organization is finished for seeds 43-46 too.

## Setup

This experiment has no runner of its own. It calls the existing `run.py`
files of the SSCL, embedding organization and Dec 3 probe experiments. For each seed `S`:

| Stage | Varies | Fixed |
|---|---|---|
| SSCL | `--seed S` | `--split-seed 42`, all hyperparameters |
| Probes at all label fractions | SSCL embeddings, `--label-seed S` | split, search grids |
| Embedding organization | SSCL embeddings, `--analysis-seed S` | split, analysis settings |

The EuroSAT partitions are identical in all five seeds. PathMNIST uses the
official partitions. All downstream runs use `--evaluate-test` with the
settings of the original experiments. Do not retune from these test scores.

The baseline encoder is frozen. Its spread across seeds comes from label
sampling (probes) or analysis randomness (clustering) only, and is expected
to be near zero for probes at 100% labels. The baseline and SSCL standard
deviations therefore do not measure the same sources of variance.

## Run

From the root of a clean checkout on Bouchet, with `.env` in place. Set
`DATA_ROOT` to the existing dataset directory if it is not `<repo>/data`. The
seed 42 embeddings are read from `experiments/2026-11-25_resnet50-sscl/results`
next to `DATA_ROOT`. Set `SEED42_ROOT` if they are elsewhere.

Print the 26 commands without submitting anything:

```bash
bash cli/2026-12-15_multi-seed-rerun/submit.sh --dry-run
```

Submit the four arrays with online W&B tracking (needs approval):

```bash
DATA_ROOT=/path/to/data bash cli/2026-12-15_multi-seed-rerun/submit.sh --real
```

Time limits come from the W&B runtimes of the seed 42 runs, with margin for
slower nodes and seeds:

| Jobs | Slowest seed 42 run | Time limit |
|---|---|---:|
| SSCL | 6 h 24 min (PathMNIST, `pe433uc1`) | 12 h |
| Dec 3 probes | 1 h 5 min (PathMNIST, `uu5utltr`) | 3 h |
| Embedding organization | no previous run; original limit kept | 4 h |

The 2 seed 42 tasks start at once. The 16 downstream tasks for seeds 43-46
start after all 8 SSCL tasks succeed. If an SSCL task fails, Slurm cancels
those 16 tasks.

To retry after a failure, wait until none of these jobs is running. Move the failed task's partial `seed<S>` directory
aside. For SSCL, also move that task's checkpoints (match both the dataset
and the seed in the file name). Then run `submit.sh --real` again. Tasks
whose output directory already holds a `summary.json` skip themselves.
`summary.json` is written before the last W&B calls, so also check that each
W&B run finished.

## Outputs

- `results/sscl/<dataset>/seed<S>/`: SSCL config, losses and embeddings.
- `results/checkpoints/`: encoder checkpoints.
- `results/significance.csv`: per-cell mean, std, paired gain, 95% interval,
  t-test p-value (`p_ttest`), exact sign-flip p-value (`p_signflip`), Holm p
  over the 12 main-table accuracy cells (`p_holm`), Holm p over the 12
  ablation accuracy cells (`p_holm_ablation`), Holm p over the 4
  clustering cells (`p_holm_cluster`) and Holm p over all 52 endpoints
  (`p_holm_all`). Written by `analyze_significance.py`, which reads
  finished runs from W&B. The 4 clustering cells have a gain and p-values too.
- `results/<experiment>/<dataset>/seed<S>/`: downstream outputs.
- W&B group `2026-12-15_multi-seed-rerun/<experiment>`, which keeps these
  runs out of the original experiments' notebooks.

## Results

`view_results.ipynb` computes these tables from W&B. It keeps only runs in
state `finished`, so failed attempts in the same group do not count.

### Probes at 1%, 10% and 100% labels

Test accuracy and test macro F1 in percent, mean ± sample standard
deviation over seeds 42-46. Seed 42 comes from the original Dec 3 runs
(`3bp7i0vt`, `uu5utltr`). Pretrained is the frozen baseline encoder, and
fine-tuned is the SSCL encoder of that seed. The probe settings were chosen
on the validation split.

A standard deviation of 0.00 for the pretrained encoder at 100% labels means
that nothing varies across seeds there. It does not show low noise. The
fine-tuned standard deviation includes the SSCL training seed, so the two
encoders do not share the same sources of variance.

#### eurosat, 100% labels

Seeds per cell: 5.

| Probe | Encoder | Accuracy | Macro F1 |
|---|---|---|---|
| logreg-raw | pretrained | 96.48 ± 0.00 | 96.36 ± 0.00 |
| logreg-raw | fine-tuned | 97.69 ± 0.14 | 97.62 ± 0.15 |
| logreg-scaled | pretrained | 96.00 ± 0.00 | 95.85 ± 0.00 |
| logreg-scaled | fine-tuned | 97.54 ± 0.19 | 97.47 ± 0.20 |
| knn-euclidean | pretrained | 93.04 ± 0.00 | 92.65 ± 0.00 |
| knn-euclidean | fine-tuned | 96.01 ± 0.22 | 95.87 ± 0.23 |
| knn-cosine | pretrained | 93.15 ± 0.00 | 92.70 ± 0.00 |
| knn-cosine | fine-tuned | 96.38 ± 0.13 | 96.27 ± 0.15 |

#### eurosat, 10% labels

Seeds per cell: 5.

| Probe | Encoder | Accuracy | Macro F1 |
|---|---|---|---|
| logreg-raw | pretrained | 94.00 ± 0.40 | 93.81 ± 0.41 |
| logreg-raw | fine-tuned | 95.79 ± 0.32 | 95.70 ± 0.32 |
| logreg-scaled | pretrained | 93.42 ± 0.25 | 93.20 ± 0.28 |
| logreg-scaled | fine-tuned | 95.83 ± 0.29 | 95.70 ± 0.31 |
| knn-euclidean | pretrained | 87.72 ± 0.31 | 86.89 ± 0.32 |
| knn-euclidean | fine-tuned | 93.75 ± 0.17 | 93.51 ± 0.20 |
| knn-cosine | pretrained | 88.31 ± 0.39 | 87.43 ± 0.48 |
| knn-cosine | fine-tuned | 94.10 ± 0.45 | 93.90 ± 0.48 |

#### eurosat, 1% labels

Seeds per cell: 5.

| Probe | Encoder | Accuracy | Macro F1 |
|---|---|---|---|
| logreg-raw | pretrained | 87.45 ± 0.67 | 86.97 ± 0.62 |
| logreg-raw | fine-tuned | 91.69 ± 0.60 | 91.46 ± 0.59 |
| logreg-scaled | pretrained | 85.99 ± 1.03 | 85.31 ± 1.04 |
| logreg-scaled | fine-tuned | 91.28 ± 0.53 | 90.97 ± 0.59 |
| knn-euclidean | pretrained | 78.15 ± 1.10 | 76.41 ± 1.08 |
| knn-euclidean | fine-tuned | 86.93 ± 0.52 | 86.39 ± 0.56 |
| knn-cosine | pretrained | 79.41 ± 1.00 | 77.80 ± 0.98 |
| knn-cosine | fine-tuned | 88.59 ± 0.94 | 88.03 ± 0.96 |

#### pathmnist, 100% labels

Seeds per cell: 5.

| Probe | Encoder | Accuracy | Macro F1 |
|---|---|---|---|
| logreg-raw | pretrained | 90.73 ± 0.07 | 87.22 ± 0.06 |
| logreg-raw | fine-tuned | 91.59 ± 0.77 | 89.22 ± 0.89 |
| logreg-scaled | pretrained | 91.01 ± 0.05 | 87.53 ± 0.06 |
| logreg-scaled | fine-tuned | 92.23 ± 0.79 | 89.78 ± 1.00 |
| knn-euclidean | pretrained | 87.42 ± 0.02 | 83.21 ± 0.01 |
| knn-euclidean | fine-tuned | 88.90 ± 1.15 | 85.92 ± 1.18 |
| knn-cosine | pretrained | 87.92 ± 0.02 | 83.71 ± 0.02 |
| knn-cosine | fine-tuned | 89.87 ± 0.87 | 86.84 ± 0.88 |

#### pathmnist, 10% labels

Seeds per cell: 5.

| Probe | Encoder | Accuracy | Macro F1 |
|---|---|---|---|
| logreg-raw | pretrained | 90.18 ± 0.22 | 86.38 ± 0.34 |
| logreg-raw | fine-tuned | 91.35 ± 0.73 | 88.16 ± 0.70 |
| logreg-scaled | pretrained | 90.07 ± 0.21 | 86.17 ± 0.21 |
| logreg-scaled | fine-tuned | 91.88 ± 0.63 | 88.92 ± 0.61 |
| knn-euclidean | pretrained | 85.00 ± 0.53 | 80.26 ± 0.64 |
| knn-euclidean | fine-tuned | 87.58 ± 1.55 | 83.76 ± 1.57 |
| knn-cosine | pretrained | 85.52 ± 0.37 | 80.76 ± 0.41 |
| knn-cosine | fine-tuned | 88.68 ± 1.27 | 84.92 ± 1.47 |

#### pathmnist, 1% labels

Seeds per cell: 5.

| Probe | Encoder | Accuracy | Macro F1 |
|---|---|---|---|
| logreg-raw | pretrained | 88.05 ± 1.05 | 83.78 ± 1.27 |
| logreg-raw | fine-tuned | 89.87 ± 1.21 | 85.87 ± 1.46 |
| logreg-scaled | pretrained | 88.14 ± 0.91 | 83.96 ± 1.21 |
| logreg-scaled | fine-tuned | 91.06 ± 1.37 | 87.39 ± 1.54 |
| knn-euclidean | pretrained | 80.18 ± 1.20 | 74.54 ± 1.24 |
| knn-euclidean | fine-tuned | 84.75 ± 1.21 | 79.46 ± 1.64 |
| knn-cosine | pretrained | 81.11 ± 0.70 | 75.58 ± 0.83 |
| knn-cosine | fine-tuned | 87.37 ± 2.33 | 83.06 ± 2.75 |

### Embedding organization

K-means ARI and NMI on the test embeddings, mean ± sample standard
deviation over seeds 42-46. Seed 42 comes from the seed 42 runs of this
experiment (`eu70rkbt`, `q8tefmag`) on the original SSCL embeddings.

| Dataset | Encoder | ARI | NMI | Seeds |
|---|---|---|---|---|
| eurosat | pretrained | 0.505 ± 0.017 | 0.610 ± 0.009 | 5 |
| eurosat | fine-tuned | 0.488 ± 0.059 | 0.675 ± 0.018 | 5 |
| pathmnist | pretrained | 0.533 ± 0.050 | 0.615 ± 0.009 | 5 |
| pathmnist | fine-tuned | 0.376 ± 0.107 | 0.562 ± 0.066 | 5 |

Paired gain (fine-tuned minus pretrained, same seed):

| Dataset | ARI gain | NMI gain |
|---|---|---|
| eurosat | -0.017 ± 0.051 (3 of 5 seeds positive) | +0.065 ± 0.011 (5 of 5 seeds positive) |
| pathmnist | -0.157 ± 0.099 (0 of 5 seeds positive) | -0.053 ± 0.066 (1 of 5 seeds positive) |

Fine-tuning raises EuroSAT NMI in all 5 seeds, but its ARI gain changes sign
across seeds. On PathMNIST, fine-tuning lowers ARI in all 5 seeds and NMI in
4 of 5.

### Statistical tests

Exploratory analysis of the 52 endpoints above: 48 probe cells and 4
clustering cells. The seeds were already inspected, so this is not a
confirmatory test. Lock the endpoints and the seed count before any new
seeds.

For each endpoint, the gain is fine-tuned minus pretrained within each seed.
The table gives the mean gain, a pointwise 95% t interval (4 degrees of
freedom), and a two-sided one-sample t-test of the 5 gains against 0. The
Holm column adjusts the p-values over all 52 endpoints, and `*` marks Holm p
below 0.05. This Holm adjustment covers all 52 endpoints. The `p_holm` column of
`results/significance.csv` adjusts only the 12 main-table accuracy comparisons,
so the two columns differ for the same cell. Probe gains are in percentage points. Clustering gains are in ARI
or NMI units. `view_results.ipynb` computes the table.

- **Holm-significant:** 28 of 52. This is all 24 EuroSAT probe cells, EuroSAT
  NMI, and 3 PathMNIST probe cells (`knn-cosine` at 100% labels macro F1,
  and `logreg-scaled` at 10% labels accuracy and macro F1).
- **Not Holm-significant:** all 21 other PathMNIST probe cells, and 3 of the 4
  clustering cells (EuroSAT ARI, PathMNIST ARI and NMI). 47 of 52 endpoints
  have raw p below 0.05, so the correction decides most PathMNIST cells.
- **PathMNIST ARI:** the gain is negative in all 5 seeds, but the Holm p of
  0.2643 does not pass. Report it as a consistent direction, not as a
  significant drop.
- **Sign-flip check:** the last column is the exact sign-flip p-value. With 5
  seeds its smallest value is 0.0625, so it cannot reject at 0.05.
- **Scope:** the tests cover seed, label-sampling and K-means variance for
  the fixed splits and test sets. They say nothing about new splits or other
  test samples. The t-test assumes roughly normal gains, which 5 seeds
  cannot check.

| Task | Dataset | Probe | Labels | Metric | Mean gain [95% CI] | Seeds up | p | Holm p | Sign-flip p |
|---|---|---|---|---|---|---|---|---|---|
| classification | eurosat | knn-cosine | 100% | accuracy | +3.23 [3.07, 3.39] | 5 of 5 | <0.0001 | <0.0001 * | 0.0625 |
| classification | eurosat | knn-cosine | 100% | macro_f1 | +3.57 [3.39, 3.76] | 5 of 5 | <0.0001 | <0.0001 * | 0.0625 |
| classification | eurosat | knn-cosine | 10% | accuracy | +5.79 [5.06, 6.51] | 5 of 5 | <0.0001 | 0.0011 * | 0.0625 |
| classification | eurosat | knn-cosine | 10% | macro_f1 | +6.47 [5.68, 7.26] | 5 of 5 | <0.0001 | 0.0010 * | 0.0625 |
| classification | eurosat | knn-cosine | 1% | accuracy | +9.17 [7.47, 10.87] | 5 of 5 | 0.0001 | 0.0044 * | 0.0625 |
| classification | eurosat | knn-cosine | 1% | macro_f1 | +10.22 [8.64, 11.80] | 5 of 5 | <0.0001 | 0.0023 * | 0.0625 |
| classification | eurosat | knn-euclidean | 100% | accuracy | +2.97 [2.69, 3.25] | 5 of 5 | <0.0001 | 0.0004 * | 0.0625 |
| classification | eurosat | knn-euclidean | 100% | macro_f1 | +3.22 [2.94, 3.50] | 5 of 5 | <0.0001 | 0.0003 * | 0.0625 |
| classification | eurosat | knn-euclidean | 10% | accuracy | +6.03 [5.63, 6.43] | 5 of 5 | <0.0001 | <0.0001 * | 0.0625 |
| classification | eurosat | knn-euclidean | 10% | macro_f1 | +6.62 [6.14, 7.11] | 5 of 5 | <0.0001 | 0.0001 * | 0.0625 |
| classification | eurosat | knn-euclidean | 1% | accuracy | +8.78 [6.99, 10.56] | 5 of 5 | 0.0002 | 0.0062 * | 0.0625 |
| classification | eurosat | knn-euclidean | 1% | macro_f1 | +9.98 [8.18, 11.78] | 5 of 5 | 0.0001 | 0.0040 * | 0.0625 |
| classification | eurosat | logreg-raw | 100% | accuracy | +1.21 [1.04, 1.38] | 5 of 5 | <0.0001 | 0.0016 * | 0.0625 |
| classification | eurosat | logreg-raw | 100% | macro_f1 | +1.26 [1.08, 1.45] | 5 of 5 | <0.0001 | 0.0020 * | 0.0625 |
| classification | eurosat | logreg-raw | 10% | accuracy | +1.79 [1.20, 2.37] | 5 of 5 | 0.0011 | 0.0296 * | 0.0625 |
| classification | eurosat | logreg-raw | 10% | macro_f1 | +1.89 [1.26, 2.52] | 5 of 5 | 0.0012 | 0.0312 * | 0.0625 |
| classification | eurosat | logreg-raw | 1% | accuracy | +4.24 [2.88, 5.59] | 5 of 5 | 0.0010 | 0.0292 * | 0.0625 |
| classification | eurosat | logreg-raw | 1% | macro_f1 | +4.49 [3.12, 5.86] | 5 of 5 | 0.0008 | 0.0258 * | 0.0625 |
| classification | eurosat | logreg-scaled | 100% | accuracy | +1.54 [1.30, 1.78] | 5 of 5 | <0.0001 | 0.0023 * | 0.0625 |
| classification | eurosat | logreg-scaled | 100% | macro_f1 | +1.62 [1.37, 1.87] | 5 of 5 | <0.0001 | 0.0023 * | 0.0625 |
| classification | eurosat | logreg-scaled | 10% | accuracy | +2.41 [1.81, 3.01] | 5 of 5 | 0.0004 | 0.0128 * | 0.0625 |
| classification | eurosat | logreg-scaled | 10% | macro_f1 | +2.50 [1.83, 3.17] | 5 of 5 | 0.0005 | 0.0168 * | 0.0625 |
| classification | eurosat | logreg-scaled | 1% | accuracy | +5.30 [3.60, 6.99] | 5 of 5 | 0.0010 | 0.0292 * | 0.0625 |
| classification | eurosat | logreg-scaled | 1% | macro_f1 | +5.65 [3.91, 7.40] | 5 of 5 | 0.0008 | 0.0261 * | 0.0625 |
| classification | pathmnist | knn-cosine | 100% | accuracy | +1.95 [0.87, 3.03] | 5 of 5 | 0.0074 | 0.1285 | 0.0625 |
| classification | pathmnist | knn-cosine | 100% | macro_f1 | +3.13 [2.04, 4.22] | 5 of 5 | 0.0013 | 0.0346 * | 0.0625 |
| classification | pathmnist | knn-cosine | 10% | accuracy | +3.16 [1.59, 4.72] | 5 of 5 | 0.0050 | 0.1053 | 0.0625 |
| classification | pathmnist | knn-cosine | 10% | macro_f1 | +4.16 [2.47, 5.85] | 5 of 5 | 0.0024 | 0.0572 | 0.0625 |
| classification | pathmnist | knn-cosine | 1% | accuracy | +6.25 [2.67, 9.83] | 5 of 5 | 0.0083 | 0.1285 | 0.0625 |
| classification | pathmnist | knn-cosine | 1% | macro_f1 | +7.48 [3.47, 11.49] | 5 of 5 | 0.0066 | 0.1285 | 0.0625 |
| classification | pathmnist | knn-euclidean | 100% | accuracy | +1.48 [0.06, 2.90] | 5 of 5 | 0.0445 | 0.2980 | 0.0625 |
| classification | pathmnist | knn-euclidean | 100% | macro_f1 | +2.71 [1.25, 4.17] | 5 of 5 | 0.0067 | 0.1285 | 0.0625 |
| classification | pathmnist | knn-euclidean | 10% | accuracy | +2.58 [0.63, 4.54] | 5 of 5 | 0.0215 | 0.2578 | 0.0625 |
| classification | pathmnist | knn-euclidean | 10% | macro_f1 | +3.50 [1.42, 5.58] | 5 of 5 | 0.0096 | 0.1337 | 0.0625 |
| classification | pathmnist | knn-euclidean | 1% | accuracy | +4.57 [2.68, 6.47] | 5 of 5 | 0.0026 | 0.0589 | 0.0625 |
| classification | pathmnist | knn-euclidean | 1% | macro_f1 | +4.93 [2.87, 6.98] | 5 of 5 | 0.0027 | 0.0589 | 0.0625 |
| classification | pathmnist | logreg-raw | 100% | accuracy | +0.86 [-0.07, 1.79] | 5 of 5 | 0.0615 | 0.3075 | 0.0625 |
| classification | pathmnist | logreg-raw | 100% | macro_f1 | +2.00 [0.94, 3.07] | 5 of 5 | 0.0064 | 0.1285 | 0.0625 |
| classification | pathmnist | logreg-raw | 10% | accuracy | +1.16 [0.06, 2.27] | 4 of 5 | 0.0426 | 0.2980 | 0.1250 |
| classification | pathmnist | logreg-raw | 10% | macro_f1 | +1.78 [0.53, 3.03] | 5 of 5 | 0.0167 | 0.2172 | 0.0625 |
| classification | pathmnist | logreg-raw | 1% | accuracy | +1.82 [-0.25, 3.89] | 5 of 5 | 0.0710 | 0.3075 | 0.0625 |
| classification | pathmnist | logreg-raw | 1% | macro_f1 | +2.09 [-0.67, 4.85] | 5 of 5 | 0.1031 | 0.3093 | 0.0625 |
| classification | pathmnist | logreg-scaled | 100% | accuracy | +1.21 [0.24, 2.19] | 5 of 5 | 0.0257 | 0.2643 | 0.0625 |
| classification | pathmnist | logreg-scaled | 100% | macro_f1 | +2.25 [1.03, 3.47] | 5 of 5 | 0.0069 | 0.1285 | 0.0625 |
| classification | pathmnist | logreg-scaled | 10% | accuracy | +1.81 [1.11, 2.51] | 5 of 5 | 0.0020 | 0.0491 * | 0.0625 |
| classification | pathmnist | logreg-scaled | 10% | macro_f1 | +2.75 [2.00, 3.49] | 5 of 5 | 0.0005 | 0.0169 * | 0.0625 |
| classification | pathmnist | logreg-scaled | 1% | accuracy | +2.92 [0.54, 5.31] | 5 of 5 | 0.0272 | 0.2643 | 0.0625 |
| classification | pathmnist | logreg-scaled | 1% | macro_f1 | +3.43 [0.42, 6.44] | 5 of 5 | 0.0342 | 0.2733 | 0.0625 |
| clustering | eurosat | kmeans | - | ari | -0.017 [-0.080, 0.046] | 3 of 5 | 0.4914 | 0.4914 | 0.5625 |
| clustering | eurosat | kmeans | - | nmi | +0.065 [0.051, 0.079] | 5 of 5 | 0.0002 | 0.0078 * | 0.0625 |
| clustering | pathmnist | kmeans | - | ari | -0.157 [-0.281, -0.034] | 0 of 5 | 0.0240 | 0.2643 | 0.0625 |
| clustering | pathmnist | kmeans | - | nmi | -0.053 [-0.134, 0.029] | 1 of 5 | 0.1459 | 0.3093 | 0.1875 |
