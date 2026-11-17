#!/bin/bash
# Run the GQA EDA (paper Figures 5 and 6, token counts, scene graph plots)
# with ./experiments/2026-11-17_gqa-eda/plot_gqa_figures.py.
#
# Create a single SLURM job. Results are saved under
# ./experiments/<experiment>/results/. Submit the job from the repo's root.
# The GQA files must exist in ./data/gqa/ (see cli/utils/download_gqa.sh).
#
# How to run:
#   sbatch --job-name=gqa-eda cli/2026-11-17_gqa-eda/run.sh --real
#
# Flags:
#   --real - enable W&B tracking (W&B mode "online") instead of a development
#           run (W&B mode "disabled")

#SBATCH --job-name=gqa-eda
#SBATCH --partition=day
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=./experiments/2026-11-17_gqa-eda/logs/%x/%j/out.out
#SBATCH --error=./experiments/2026-11-17_gqa-eda/logs/%x/%j/err.err
#SBATCH --mail-user=mike.gee@yale.edu
#SBATCH --mail-type=BEGIN,END,FAIL

experiment="2026-11-17_gqa-eda"
mkdir -p ./experiments/${experiment}/logs ./experiments/${experiment}/results
set -e

source ./cli/utils/utils.sh
log_slurm_info
activate_uv_env
load_env_vars

# Initialize W&B arguments
wandb_mode="disabled"
real=false
seed=0

# Update variables based on command line flags
for arg in "$@"; do
    case "$arg" in
    --real) real=true ;;
    *)
        echo "Unknown argument: $arg (expected --real)" >&2
        exit 1
        ;;
    esac
done

# Update W&B arguments based on --real flag
if [[ "$real" == "true" ]]; then
    wandb_mode="online"
fi

run_python_script() {
    uv run python ./experiments/2026-11-17_gqa-eda/plot_gqa_figures.py \
        --experiment "$experiment" \
        --seed "$seed" \
        --wandb-mode "$wandb_mode"
}

if run_python_script; then
    log_info "Successfully ran plot_gqa_figures.py"
    log_error "No errors"
    echo "[$(get_timestamp)] Done" >"$(get_done_file "$experiment")"
    exit 0
else
    log_error "Job failed for $(log_slurm_info)!"
    exit 1
fi
