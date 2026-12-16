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

Status: scaffolded. No real runs yet.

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
- `results/<experiment>/<dataset>/seed<S>/`: downstream outputs.
- W&B group `2026-12-15_multi-seed-rerun/<experiment>`, which keeps these
  runs out of the original experiments' notebooks.

## Results

Not run yet. `view_results.ipynb` aggregates the runs from W&B.
