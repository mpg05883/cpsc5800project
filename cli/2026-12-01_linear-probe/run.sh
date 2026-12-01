#!/bin/bash
# Fit probes using previously extracted features on a CPU compute node.
# Submit with submit.sh from the project root.

#SBATCH --job-name=linear-probe
#SBATCH --partition=day
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=experiments/2026-12-01_linear-probe/logs/%x-%j.out
#SBATCH --error=experiments/2026-12-01_linear-probe/logs/%x-%j.err

set -euo pipefail
experiment="2026-12-01_linear-probe"
source ./cli/utils/utils.sh

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    log_error "Submit this script with sbatch from the project root."
    exit 1
fi

load_env_vars
export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
log_info "$(log_slurm_info)"
uv run --locked python "experiments/${experiment}/run.py" "$@"
log_info "Linear probe job completed."
echo "[$(get_timestamp)] Done" >"$(get_done_file "$experiment")"
