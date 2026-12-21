# Ablations of SSCL adaptation on EuroSAT

Status: scaffolded. Nothing has run.

## Objective

Test which design choices of the SSCL adaptation matter for the SSCL gain
over the frozen baseline. Each variant changes one setting of the main
configuration and keeps everything else fixed. The paper's Section 6.6
(Ablations) lists the four axes: augmentations, pre-trained encoders,
training duration and loss.

The idea and the success criteria are in
[the writeup](../../notes/writeups/ablations.md).

## Variants

All variants run on EuroSAT with seed 42 and split seed 42. The main
configuration (the existing seed 42 run of
[ResNet-50 SSCL](../2026-11-25_resnet50-sscl/README.md)) is the reference
and is not rerun. Cost is in SSCL runs of 20 epochs on EuroSAT.

| Variant | Axis | Change from the main configuration | Cost |
|---|---|---|---|
| `aug-crop-only` | Augmentation | Random resized crop only | 1 |
| `aug-no-blur` | Augmentation | Crop and color jitter, no blur | 1 |
| `aug-no-jitter` | Augmentation | Crop and blur, no color jitter | 1 |
| `ep5` | Duration | 5 epochs instead of 20 | 0.25 |
| `ep10` | Duration | 10 epochs instead of 20 | 0.5 |
| `temp0.1` | Loss | NT-Xent temperature 0.1 instead of 0.2 | 1 |
| `temp0.5` | Loss | NT-Xent temperature 0.5 instead of 0.2 | 1 |
| `enc-v1` | Encoder | `IMAGENET1K_V1` checkpoint instead of `IMAGENET1K_V2` | 1 |

The `enc-v1` variant changes both encoders, so its frozen baseline also
changes. Compare its SSCL gain over its own baseline, not its raw accuracy
against the reference. It uses the preprocessing transforms of the V1
checkpoint.

## Setup

This experiment has no runner of its own. For each variant it calls two
existing `run.py` files:

| Stage | Script | Settings |
|---|---|---|
| SSCL | `experiments/2026-11-25_resnet50-sscl/run.py` | New flags `--augmentation` and `--weights`, plus the existing `--epochs` and `--temperature` |
| Probes | `experiments/2026-12-03_probe-full-labels/run.py` | `--variants logreg-raw knn-cosine`, 1%, 10% and 100% labels, `--label-seed 42`, `--evaluate-test` |

The two probes are the ones in the paper's main table. The new SSCL flags
default to the main configuration, so existing runs do not change.
Embedding organization is not run. Do not retune from the test scores.

## Compute plan

One Slurm job on `gpu_devel`: 2 GPUs, 12 CPUs, one worker per GPU, each
worker running its variants in sequence. The partition allows one running
job per user, so there is no job array.

| Worker | GPU | Variants | SSCL runs |
|---|---|---|---|
| 0 | 0 | `aug-crop-only`, `aug-no-blur`, `aug-no-jitter`, `ep5` | 3.25 |
| 1 | 1 | `temp0.1`, `temp0.5`, `enc-v1`, `ep10` | 3.5 |

Numbers behind the `#SBATCH` header of `cli/2026-12-19_ablations/ablations.sh`.
All measurements are from W&B runs of this project.

| Quantity | Value | Source |
|---|---|---|
| SSCL time, EuroSAT, 20 epochs | 3,279 s mean (3,245 to 3,307 s) | W&B `_runtime`, seeds 43 to 46, RTX 5000 Ada |
| Probe time, EuroSAT | 765 s | W&B `_runtime`, seed 42 run of `2026-12-03_probe-full-labels`, the largest of 5 EuroSAT runs |
| Longest worker | 3.5 x 3,279 s + 4 x 765 s = 14,537 s | Worker 1 |
| Time limit | 14,537 s x 1.2 = 04:51:00 | 20 percent margin, below 6 h |
| Peak process memory, SSCL | 2,650 MB | W&B `system.proc.memory.rssMB`, largest of 2 EuroSAT runs checked (2,650 MB and 2,521 MB) |
| Peak process memory, probes | 1,838 MB | W&B `system.proc.memory.rssMB`, one EuroSAT run |
| Memory limit | 48 GB | 2 workers x (1 main + 6 loader processes) x 2,650 MB = 37.1 GB, plus 20 percent |

Caveats:

- Time scales linearly with epochs, so `ep5` and `ep10` are slightly
  overestimated. The fixed cost of embedding extraction is inside the
  measured SSCL time.
- The measured GPUs are RTX 5000 Ada and A40 on the `gpu` partition. The
  `gpu_devel` partition holds other GPU types, and the job does not pin
  one. A faster GPU finishes sooner. A slower one could hit the limit.
- Probe times were measured with 48 or more CPUs. Each worker has 6. The
  probe time is the least certain number. The 765 s value is the largest
  measured, but a 6 CPU run could be slower.
- Loader processes were not measured. The memory bound is deliberately
  large and still far below the 256 GB cap.
- PathMNIST is not included. One PathMNIST SSCL run takes 15,002 s on
  average (4.2 h) and one probe run 3,328 s, so a single run needs about
  6.1 h with margin on one GPU. That is above the `gpu_devel` limit.

## Run

From the root of a clean checkout on Bouchet, with `.env` in place. Set
`DATA_ROOT` if the datasets are not in `<repo>/data`.

Print the 16 commands without running anything:

```bash
DRY_RUN=1 bash cli/2026-12-19_ablations/ablations.sh
```

Check the request without submitting:

```bash
mkdir -p experiments/2026-12-19_ablations/logs
sbatch --test-only cli/2026-12-19_ablations/ablations.sh
```

Run a dev job first. It trains each variant for 1 epoch on 64 images, skips
the probes (they need complete embeddings), never logs to W&B, and writes to
`results-dev/`. It checks the new flags, the `v1` checkpoint download, both
GPUs and the paths in minutes:

```bash
mkdir -p experiments/2026-12-19_ablations/logs
DEV=1 sbatch --time=00:30:00 cli/2026-12-19_ablations/ablations.sh
```

Submit with online W&B tracking (needs approval). Without `REAL=1` the job
runs and saves results to disk only:

```bash
mkdir -p experiments/2026-12-19_ablations/logs
REAL=1 sbatch cli/2026-12-19_ablations/ablations.sh
```

Run another seed (one seed per job, because two seeds exceed the 6 h
limit). `sbatch` passes `SEED` to the job. Results go to
`results/seed<SEED>/`, and the W&B runs record the seed in their config:

```bash
mkdir -p experiments/2026-12-19_ablations/logs
SEED=43 REAL=1 sbatch cli/2026-12-19_ablations/ablations.sh
```

Run the same 8 variants on PathMNIST (seed 42). One PathMNIST SSCL run
takes about 4.2 h, so a run plus its probes does not fit the 6 h `gpu_devel`
limit. `ablations_pathmnist.sh` requests 2 GPUs on the `gpu` partition for
23:29:00 and 86G (numbers from W&B are in its header). Results go to
`results/pathmnist/`:

```bash
mkdir -p experiments/2026-12-19_ablations/logs
sbatch --test-only cli/2026-12-19_ablations/ablations_pathmnist.sh
REAL=1 sbatch cli/2026-12-19_ablations/ablations_pathmnist.sh
```

On `gpu_devel` (6 h cap, one queued job per user) a full-length PathMNIST
variant needs about 5.5 h, so the grid runs as 4 jobs, two variants each
(`JOB=1..4`, job 4 is short: add `--time=04:00:00`). Chain them so each one
is submitted after the previous one ends:

```bash
CHAIN_SCRIPT=cli/2026-12-19_ablations/ablations_pathmnist_devel.sh CHAIN_VAR=JOB REAL=1 \
    bash cli/2026-12-19_ablations/chain_seeds.sh 1 2 3 4
```

Slurm opens the log files before the script runs, so the `mkdir` must come
first. A rerun also moves stale checkpoints of a failed variant aside.

A rerun skips variants that have a `summary.json`. A partial output folder
moves to `<name>.incomplete-<job id>`. When all variants finish, the job
writes the done marker through `get_done_file`.

## Outputs

- `results/sscl/<variant>/` (seeds other than 42: `results/seed<SEED>/sscl/<variant>/`): SSCL config, losses, embeddings.
- `results/probes/<variant>/`: selected probes, validation trials, summary.
- `results/checkpoints/`: encoder checkpoints, 2 per variant.
- `logs/ablations-<job id>.out`, `.err`, and `-gpu0.log`, `-gpu1.log`.
- W&B groups `2026-12-19_ablations/2026-11-25_resnet50-sscl` and
  `2026-12-19_ablations/2026-12-03_probe-full-labels`.

`view_results.ipynb` compares every variant with the reference.

## Interpretation

Each variant has one seed, so the table has no confidence intervals. Judge
a difference against the seed spread of the main configuration in the
[multi-seed rerun](../2026-12-15_multi-seed-rerun/README.md), and treat
smaller differences as noise.
