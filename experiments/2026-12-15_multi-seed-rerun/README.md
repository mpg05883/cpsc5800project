# Multi-seed rerun of the SSCL and downstream experiments

## Objective

Rerun five experiments on seeds 43, 44, 45 and 46, so that each result can
be reported over five seeds (with the original seed 42):

- [ResNet-50 SSCL](../2026-11-25_resnet50-sscl/README.md)
- [Linear probe](../2026-12-01_linear-probe/README.md)
- [KNN probe](../2026-12-01_knn-probe/README.md)
- [Embedding organization](../2026-12-01_embedding-organization/README.md)
- [Probes at 1%, 10% and 100% labels](../2026-12-03_probe-full-labels/README.md)

Status: scaffolded. No real runs yet.

## Setup

This experiment has no runner of its own. It calls the five existing
`run.py` files. For each seed `S`:

| Stage | Varies | Fixed |
|---|---|---|
| SSCL | `--seed S` | `--split-seed 42`, all hyperparameters |
| Linear, KNN and full-label probes | SSCL embeddings, `--label-seed S` | split, search grids |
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
`DATA_ROOT` to the existing dataset directory if it is not `<repo>/data`.

Print the 40 commands without submitting anything:

```bash
bash cli/2026-12-15_multi-seed-rerun/submit.sh --dry-run
```

Submit both arrays with online W&B tracking (needs approval):

```bash
DATA_ROOT=/path/to/data bash cli/2026-12-15_multi-seed-rerun/submit.sh --real
```

The downstream array starts after all 8 SSCL tasks succeed. If an SSCL task
fails, Slurm cancels the downstream array.

To retry after a failure, move the failed task's partial `seed<S>` directory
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
