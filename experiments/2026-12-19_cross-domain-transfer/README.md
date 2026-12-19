# Cross-domain transfer of SSCL-adapted encoders

## Objective

Adapt an encoder with SSCL on one dataset, freeze it, and evaluate its
embeddings on the other dataset with newly trained probes. This tells us
whether contrastive adaptation learns transferable features or only
domain-specific ones. The hypothesis and success criteria are in
[the writeup](../../notes/writeups/cross-domain-transfer.md).

Status: scaffolded. Nothing has run. The extraction script is not tested on
real data or checkpoints yet.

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
   fits the probes `logreg-raw` and `knn-cosine` (the main-table probes) at
   1%, 10% and 100% labels, with `--label-seed S` and `--evaluate-test`.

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

Not run yet. A results notebook comes after the first finished run.

## Resubmitting after a timeout or crash

The job skips items whose `summary.json` exists. A step that stopped
midway leaves a directory without `summary.json`. On resubmit, the job
renames that directory to `<dir>.incomplete-<jobid>` and reruns the step.
Nothing is deleted. Remove the `.incomplete-*` directories by hand when
you no longer need them.
