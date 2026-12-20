# Cross-domain transfer of SSCL-adapted encoders

## Objective

Adapt an encoder with SSCL on one dataset, freeze it, and evaluate its
embeddings on the other dataset with newly trained probes. This tells us
whether contrastive adaptation learns transferable features or only
domain-specific ones. The hypothesis and success criteria are in
[the writeup](../../notes/writeups/cross-domain-transfer.md).

Status: finished. Slurm job 37775098 ran all 10 items with W&B tracking on
(10 finished runs in the W&B group below). See [Results](#results).

## Setup

No SSCL training happens here. The experiment reuses the SSCL encoder
checkpoints of seeds 42-46 from
[the SSCL experiment](../2026-11-25_resnet50-sscl/README.md) (seed 42) and
[the multi-seed rerun](../2026-12-15_multi-seed-rerun/README.md) (seeds
43-46). For each direction and seed (2 x 5 = 10 items):

1. `extract_embeddings.py` loads the source dataset's SSCL encoder, and the
   ImageNet baseline, and embeds the train, validation and test partitions
   of the target dataset. The output has the layout of an SSCL run, so the
   probe script reads it unchanged. The baseline columns reproduce the
   existing baseline embeddings of the target.
2. [`2026-12-03_probe-full-labels/run.py`](../2026-12-03_probe-full-labels/README.md)
   fits the probes `logreg-raw` and `knn-cosine` at 1%, 10% and 100% labels
   (`knn-cosine` is the main-table `knn` probe. `logreg-raw` is the
   ablation `log-reg` without feature standardization, not the main-table
   `log-reg`), with `--label-seed S` and `--evaluate-test`.

| Direction | Encoder adapted on | Probed on |
|---|---|---|
| `eurosat_to_pathmnist` | EuroSAT | PathMNIST |
| `pathmnist_to_eurosat` | PathMNIST | EuroSAT |

The in-domain SSCL and baseline results needed for comparison already exist
in the multi-seed rerun. Seeds, splits and probe grids match those runs.
Do not retune from test scores.

## Run

From the project root on Bouchet, with `.env` in place. Set `DATA_ROOT`,
`SEED42_ROOT` and `MULTI_SEED_ROOT` if the datasets and SSCL results are
not in the default places (see the header of `transfer.sh`).

Print the 20 commands without running anything:

```bash
bash cli/2026-12-19_cross-domain-transfer/submit.sh --dry-run
```

Ask Slurm to validate the job and estimate its start, without submitting:

```bash
bash cli/2026-12-19_cross-domain-transfer/submit.sh --test-only
```

Submit it (W&B tracking is off):

```bash
sbatch cli/2026-12-19_cross-domain-transfer/transfer.sh
```

Submit it with online W&B tracking (needs approval first):

```bash
REAL=1 sbatch cli/2026-12-19_cross-domain-transfer/transfer.sh
```

`sbatch` needs `experiments/2026-12-19_cross-domain-transfer/logs/` to
exist. `submit.sh --test-only` and `--submit` create it.

## Resources

One job on `gpu_devel` with 2 GPUs. The queue allows one running and one
submitted job per user, so there is no job array. Two workers run in
parallel, one per GPU. Each loops over its items. If an item fails, its
worker stops and the job exits with an error. A rerun skips finished items.

| Value | Setting | Source |
|---|---|---|
| Partition limits | 6 h, 2 GPUs, 12 CPUs, 256G | `docs/clusters/bouchet.md` |
| Embedding time, PathMNIST target | at most 173 s | W&B `_runtime` minus last epoch `_runtime` of 10 finished SSCL PathMNIST and EuroSAT runs; includes the checkpoint upload |
| Embedding time, EuroSAT target | at most 34 s | same |
| Probe time, PathMNIST | at most 3927 s | W&B `_runtime`, run `uu5utltr` (seed 42), all 4 variants on 4 CPUs |
| Probe time, EuroSAT | at most 765 s | W&B `_runtime`, run `3bp7i0vt` |
| Longest worker | 12300 s (3 h 25 min) | 3 PathMNIST items x (173 + 3927) s |
| Time limit | 04:10:00 | 12300 s + 20% = 14760 s, rounded up |
| Memory, main process | 6.43 GB SSCL, 6.15 GB probes | W&B `system.proc.memory.rssMB` maxima, runs `g4rkt4qp` and `uu5utltr` |
| Memory limit | 40G | 2 workers x 6.43 GB = 12.9 GB, plus room for data loader processes, which W&B does not record |
| GPU memory | 6.8 GB at most | W&B GPU memory, SSCL training; embedding needs less |

Worker 0 takes the 3 EuroSAT-to-PathMNIST items of seeds 42-44. Worker 1
takes seeds 45-46 of that direction and all 5 items of the other. Its
estimate is 2 x 4100 s + 5 x 799 s = 12195 s.

After the first run, compare `sacct -j <jobid> --format=JobID,Elapsed,MaxRSS`
with these numbers and shrink the limits if they are loose.

## Outputs

- `results/embeddings/<source>_to_<target>_seed<S>/`: config, summary and
  paired embeddings (about 1.8 GB for PathMNIST targets).
- `results/probes/<source>_to_<target>_seed<S>/`: probe outputs.
- W&B group `2026-12-19_cross-domain-transfer/2026-12-03_probe-full-labels`.
  Filter on `source_config.encoder_source_dataset` for the source encoder.
- `logs/`: Slurm logs and the `done.done` marker.

## Results

Source: the 10 finished W&B runs of the group above. The in-domain SSCL
and frozen results come from the earlier experiments. Reproduce the table
with:

```bash
uv run python experiments/2026-12-19_cross-domain-transfer/analyze_transfer.py
```

The script writes `records.csv` and `summary.csv` to `results/analysis/`.
Test accuracy in %, mean over seeds 42-46. "Transfer" is the encoder
adapted on the other dataset. "Gain" is Transfer minus Frozen, paired by
seed. Holm p is a two-sided paired t-test adjusted over these 12
comparisons. `log-reg` here is `logreg-raw`.

| Target | Probe | Labels | Frozen | Transfer | In-domain SSCL | Gain | Holm p |
|---|---|---|---|---|---|---|---|
| EuroSAT | `log-reg` | 1% | 87.47 | 79.39 | 91.69 | -8.07 | 0.001 |
| EuroSAT | `log-reg` | 10% | 94.03 | 89.84 | 95.79 | -4.19 | <0.001 |
| EuroSAT | `log-reg` | 100% | 96.41 | 93.94 | 97.69 | -2.47 | 0.010 |
| EuroSAT | `knn` | 1% | 79.51 | 69.90 | 88.59 | -9.61 | 0.007 |
| EuroSAT | `knn` | 10% | 88.39 | 81.37 | 94.10 | -7.02 | 0.001 |
| EuroSAT | `knn` | 100% | 93.11 | 88.09 | 96.38 | -5.02 | 0.010 |
| PathMNIST | `log-reg` | 1% | 88.04 | 83.63 | 89.87 | -4.41 | 0.111 |
| PathMNIST | `log-reg` | 10% | 90.20 | 89.31 | 91.35 | -0.89 | 0.235 |
| PathMNIST | `log-reg` | 100% | 90.74 | 91.32 | 91.59 | +0.58 | 0.111 |
| PathMNIST | `knn` | 1% | 81.11 | 71.64 | 87.37 | -9.47 | 0.006 |
| PathMNIST | `knn` | 10% | 85.52 | 78.45 | 88.68 | -7.07 | 0.003 |
| PathMNIST | `knn` | 100% | 87.94 | 81.47 | 89.87 | -6.47 | 0.001 |

Observations:

- Transfer is below the frozen ImageNet baseline in 11 of 12 settings. The
  loss is negative in all 5 seeds in 10 of them.
- 9 of 12 losses are significant after Holm correction: all 6 EuroSAT
  settings and the 3 PathMNIST `knn` settings. The 3 PathMNIST `log-reg`
  settings are not significant.
- The only positive gain is PathMNIST `log-reg` at 100% labels (+0.58,
  5 of 5 seeds, Holm p 0.111). It is not significant.
- With 5 seeds a sign-flip test cannot go below two-sided p 0.0625, so the
  consistent signs are not significance on their own.
- `knn` loses more than `log-reg`. The loss shrinks as labels increase.
- In-domain SSCL is above Transfer in every setting (0.27 to 18.69 points).
- The Frozen baseline here matches the baseline of the earlier
  in-domain runs within 0.4 points. The cause of the gap is unchecked.

Why transfer is worse is not tested. Hypotheses: SSCL on one domain
specializes the whole encoder and overwrites ImageNet features, the
learned augmentation invariances do not fit the other domain, and the
embedding geometry is distorted, which hurts `knn` most. Possible tests:
sweep the adaptation epochs, use a lower learning rate or freeze early
layers.

## Resubmitting after a timeout or crash

The job skips items whose `summary.json` exists. A step that stopped
midway leaves a directory without `summary.json`. On resubmit, the job
renames that directory to `<dir>.incomplete-<jobid>` and reruns the step.
Nothing is deleted. Remove the `.incomplete-*` directories by hand when
you no longer need them.
