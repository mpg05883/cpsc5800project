#!/bin/bash
# The 8 SSCL ablation variants on PathMNIST (seed 42) on gpu_devel: 6 h max,
# 2 GPUs, 12 CPUs, 256 GB and ONE queued job per user. One full-length
# PathMNIST variant takes about 5.5 h (SSCL plus probes), so the grid is
# split into 4 jobs that run one after another. Each job runs 2 workers,
# one per GPU. Select the job with JOB=1..4:
#   JOB=1  aug-crop-only | aug-no-blur
#   JOB=2  aug-no-jitter | enc-v1
#   JOB=3  temp0.1       | temp0.5
#   JOB=4  ep5           | ep10     (short: use --time=04:00:00)
# Submit them one at a time, or chain them (see chain_seeds.sh):
#   REAL=1 JOB=1 sbatch cli/2026-12-19_ablations/ablations_pathmnist_devel.sh
#
# Time, from W&B (PathMNIST, 20 epochs): SSCL 16,318 s (slowest measured,
# A40) and probes 3,328 s (upper bound, 2 variants run) give 19,646 s =
# 5.46 h per full-length variant. That is 9 percent under the 6 h cap, not
# the usual 20 percent margin. With the mean SSCL time (15,002 s) it is
# 5.09 h. A job that times out can be resubmitted: finished variants are
# skipped and a partial one restarts. Job 4: ep10 = 0.5 x 16,318 s + 3,328 s
# = 11,487 s, plus 20 percent = 3.83 h, so --time=04:00:00 is enough.
# Memory, from W&B (peak process RSS): SSCL 5,080 MB. Bound 2 x (1 + 6) x
# 5,080 MB = 71.1 GB, plus 20 percent = 85.3 GB, so 86G.
#
# Check the request: mkdir -p experiments/2026-12-19_ablations/logs
#   JOB=1 sbatch --test-only cli/2026-12-19_ablations/ablations_pathmnist_devel.sh
# Print the commands: JOB=1 DRY_RUN=1 bash <this file>

#SBATCH --job-name=ablations-pathmnist-devel
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=86G
#SBATCH --time=06:00:00
#SBATCH --mail-user=mike.gee@yale.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=experiments/2026-12-19_ablations/logs/%x-%j.out
#SBATCH --error=experiments/2026-12-19_ablations/logs/%x-%j.err

set -euo pipefail
case "${JOB:-}" in
    1) export WORKER0_VARIANTS="aug-crop-only" WORKER1_VARIANTS="aug-no-blur" ;;
    2) export WORKER0_VARIANTS="aug-no-jitter" WORKER1_VARIANTS="enc-v1" ;;
    3) export WORKER0_VARIANTS="temp0.1" WORKER1_VARIANTS="temp0.5" ;;
    4) export WORKER0_VARIANTS="ep5" WORKER1_VARIANTS="ep10" ;;
    *) echo "Set JOB to 1, 2, 3 or 4." >&2; exit 1 ;;
esac
export DATASET=pathmnist
exec bash cli/2026-12-19_ablations/ablations.sh
