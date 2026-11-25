#!/bin/bash
# Set up the environment, optionally extract the verified archives, and
# generate the image EDA. Use submit.sh to create the log directory first.

#SBATCH --job-name=image-eda
#SBATCH --partition=day
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=experiments/2026-11-24_image-datasets-eda/logs/%x-%j.out
#SBATCH --error=experiments/2026-11-24_image-datasets-eda/logs/%x-%j.err

set -euo pipefail

experiment="2026-11-24_image-datasets-eda"
source ./cli/utils/utils.sh
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    log_error "Submit this script with sbatch from the project root."
    exit 1
fi

prepare_data=false
setup_only=false
wandb_mode="disabled"
for arg in "$@"; do
    case "$arg" in
        --prepare-data) prepare_data=true ;;
        --setup-only) setup_only=true ;;
        --real) wandb_mode="online" ;;
        *) log_error "Unknown argument: $arg"; exit 2 ;;
    esac
done
if [[ "$setup_only" == true && "$prepare_data" == true ]]; then
    log_error "Choose --setup-only or --prepare-data."
    exit 2
fi

log_info "$(log_slurm_info)"
export PATH="$HOME/.local/bin:$PATH"
export WANDB_MODE="$wandb_mode"
export MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"

bash cli/utils/setup_image_environment.sh
if [[ "$setup_only" != true ]]; then
    if [[ "$prepare_data" == true ]]; then
        bash cli/utils/download_image_datasets.sh prepare
    fi
    uv run --locked python "experiments/${experiment}/run.py" \
        --seed 42 --wandb-mode "$wandb_mode"
fi

log_info "Job completed."
echo "[$(get_timestamp)] Done" >"$(get_done_file "$experiment")"
