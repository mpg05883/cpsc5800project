#!/bin/bash
# Array task: one SSCL run for one dataset and training seed.
# Task IDs 0-3 are EuroSAT and 4-7 are PathMNIST, seeds 43-46.
# Submit with submit.sh. With DRY_RUN=1, print the command and exit.

#SBATCH --job-name=multi-seed-sscl
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-7
#SBATCH --mail-user=mike.gee@yale.edu
#SBATCH --mail-type=END,FAIL
#SBATCH --output=experiments/2026-12-15_multi-seed-rerun/logs/%x-%A_%a.out
#SBATCH --error=experiments/2026-12-15_multi-seed-rerun/logs/%x-%A_%a.err

set -euo pipefail
experiment="2026-12-15_multi-seed-rerun"
source_experiment="2026-11-25_resnet50-sscl"
datasets=(eurosat pathmnist)
seeds=(43 44 45 46)

task="${SLURM_ARRAY_TASK_ID:?Set by Slurm, or by hand for a dry run.}"
dataset="${datasets[task / 4]}"
seed="${seeds[task % 4]}"
results="experiments/${experiment}/results"

cmd=(uv run --locked python "experiments/${source_experiment}/run.py"
    --dataset "$dataset" --seed "$seed" --split-seed 42
    --device cuda --num-workers "${SLURM_CPUS_PER_TASK:-4}"
    --data-root "${DATA_ROOT:-$PWD/data}"
    --output-dir "${results}/sscl/${dataset}/seed${seed}"
    --checkpoint-dir "${results}/checkpoints"
    --wandb-group "${experiment}/${source_experiment}"
    --real)

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    echo "${cmd[*]}"
    exit 0
fi
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this script with submit.sh from the project root." >&2
    exit 1
fi

source ./cli/utils/utils.sh
output="${results}/sscl/${dataset}/seed${seed}"
if [[ -f "${output}/summary.json" ]]; then
    log_info "Already complete, skipping: ${output}"
    exit 0
fi
load_env_vars
export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
log_info "$(log_slurm_info)"
"${cmd[@]}"
log_info "SSCL task completed."
echo "[$(get_timestamp)] Done" >"$(get_done_file "$experiment")"
