#!/bin/bash
# The 8 SSCL ablation variants on PathMNIST, seed 42 (see ablations.sh).
# One job, two workers (one per GPU), on the gpu partition, because one
# PathMNIST SSCL run (about 4.2 h) plus its probes does not fit the 6 h
# gpu_devel limit and the whole grid needs about 18 h on 2 GPUs.
#
# Time limit, from W&B (PathMNIST, 20 epochs; see the experiment README):
#   SSCL 16,318 s per 20 epochs (slowest measured, A40, seed 46; the mean
#   of seeds 43-46 is 15,002 s). The gpu partition has several GPU types,
#   so the slowest measured time is used.
#   Probes 3,328 s per run (mean of seeds 43-46, 4 variants x 3 fractions;
#   only 2 variants run here, so this is an upper bound).
#   Run cost in SSCL units: aug x3, enc-v1, temp x2 = 1 each, ep10 = 0.5,
#   ep5 = 0.25. Worker 0 is the longest at 3.5 units:
#   3.5 x 16,318 s + 4 x 3,328 s = 70,425 s. Plus 20 percent = 84,510 s
#   = 23:28:30, rounded up to 23:29:00. The gpu limit is 2 days.
# Memory, from W&B (peak process RSS): SSCL 5,080 MB, probes 6,091 MB.
#   DataLoader workers are not in that number, so the bound is
#   2 x (1 + 6) x 5,080 MB = 71.1 GB. Plus 20 percent = 85.3 GB, so 86G.
#
# Check the request without submitting:
#   mkdir -p experiments/2026-12-19_ablations/logs
#   sbatch --test-only cli/2026-12-19_ablations/ablations_pathmnist.sh
# Print the commands: DRY_RUN=1 bash cli/2026-12-19_ablations/ablations_pathmnist.sh
# Submit with online W&B tracking (needs approval): REAL=1 sbatch <this file>

#SBATCH --job-name=ablations-pathmnist
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=12
#SBATCH --mem=86G
#SBATCH --time=23:29:00
#SBATCH --mail-user=mike.gee@yale.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=experiments/2026-12-19_ablations/logs/%x-%j.out
#SBATCH --error=experiments/2026-12-19_ablations/logs/%x-%j.err

set -euo pipefail
export DATASET=pathmnist
# Worker 0 runs 3.5 units and worker 1 runs 3.25 units. Rebalance if the
# defaults of ablations.sh change.
exec bash cli/2026-12-19_ablations/ablations.sh
