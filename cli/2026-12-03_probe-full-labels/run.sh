#!/bin/bash
# Fit probes using previously extracted features on a CPU compute node.
# Submit with submit.sh from the project root.

#SBATCH --job-name=probe-full-labels
#SBATCH --partition=day
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/2026-12-03_probe-full-labels/logs/%x-%j.out
#SBATCH --error=experiments/2026-12-03_probe-full-labels/logs/%x-%j.err

set -euo pipefail
experiment="2026-12-03_probe-full-labels"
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
log_info "Probe job completed."
echo "[$(get_timestamp)] Done" >"$(get_done_file "$experiment")"
