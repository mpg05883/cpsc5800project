#!/bin/bash
# Diagnose the validation-to-test gap of one probe run on a CPU node.
# Submit from the project root:
#   bash cli/2026-12-03_probe-full-labels/submit_domain_shift.sh \
#       --probe-dir "$PROBE_DIR"
# PROBE_DIR is a probe run directory, such as
# experiments/2026-12-03_probe-full-labels/results/pathmnist/RUN_ID

#SBATCH --job-name=domain-shift
#SBATCH --partition=day
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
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
uv run --locked python "experiments/${experiment}/analyze_domain_shift.py" "$@"
log_info "Domain shift analysis completed."
echo "[$(get_timestamp)] Done" >"$(get_done_file "$experiment")"
