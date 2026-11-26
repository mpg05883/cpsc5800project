#!/bin/bash
# Train one image encoder on a GPU compute node.
# Submit with submit.sh from the repository root.

#SBATCH --job-name=resnet50-sscl
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/2026-11-25_resnet50-sscl/logs/%x-%j.out
#SBATCH --error=experiments/2026-11-25_resnet50-sscl/logs/%x-%j.err

set -euo pipefail
experiment="2026-11-25_resnet50-sscl"
source ./cli/utils/utils.sh

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    log_error "Submit this script with sbatch from the project root."
    exit 1
fi

load_env_vars
export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
log_info "$(log_slurm_info)"
uv run --locked python "experiments/${experiment}/run.py" \
    --device cuda --num-workers "${SLURM_CPUS_PER_TASK:-4}" "$@"
log_info "SSCL job completed."
echo "[$(get_timestamp)] Done" >"$(get_done_file "$experiment")"
