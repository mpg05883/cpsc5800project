#!/bin/bash
# Array task: one downstream experiment for one dataset and seed.
# Tasks 0-7: embedding organization, and tasks 8-15: probes at all label
# fractions, each for 2 datasets x 4 seeds (43-46) on the new SSCL
# embeddings. Tasks 16-17: embedding organization at seed 42, on the
# embeddings of the original SSCL jobs in SEED42_ROOT. The Dec 3 probes
# cover the Dec 1 linear and KNN probes, so those have no tasks.
# Submit with submit.sh, which sets each experiment's time limit (4 h for
# embedding organization, 3 h for the Dec 3 probes). With DRY_RUN=1, print the command and exit.

#SBATCH --job-name=multi-seed-downstream
#SBATCH --partition=day
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-15
#SBATCH --mail-user=mike.gee@yale.edu
#SBATCH --mail-type=END,FAIL
#SBATCH --output=experiments/2026-12-15_multi-seed-rerun/logs/%x-%A_%a.out
#SBATCH --error=experiments/2026-12-15_multi-seed-rerun/logs/%x-%A_%a.err

set -euo pipefail
experiment="2026-12-15_multi-seed-rerun"
sources=(2026-12-01_embedding-organization 2026-12-03_probe-full-labels)
seed_flags=(--analysis-seed --label-seed)
datasets=(eurosat pathmnist)
seeds=(43 44 45 46)

seed42_jobs=(34779582 34799950)
data_root="${DATA_ROOT:-$PWD/data}"
seed42_root="${SEED42_ROOT:-$(dirname "$data_root")/experiments/2026-11-25_resnet50-sscl/results}"
results="experiments/${experiment}/results"

task="${SLURM_ARRAY_TASK_ID:?Set by Slurm, or by hand for a dry run.}"
if ((task < 16)); then
    which=$((task / 8))
    dataset_id=$((task / 4 % 2))
    dataset="${datasets[dataset_id]}"
    seed="${seeds[task % 4]}"
    embeddings="${results}/sscl/${dataset}/seed${seed}"
else
    which=0
    dataset_id=$((task % 2))
    dataset="${datasets[dataset_id]}"
    seed=42
    embeddings="${seed42_root}/${dataset}/${seed42_jobs[dataset_id]}"
fi
source_experiment="${sources[which]}"

cmd=(uv run --locked python "experiments/${source_experiment}/run.py"
    --embedding-dir "$embeddings"
    "${seed_flags[which]}" "$seed"
    --data-root "$data_root"
    --output-dir "${results}/${source_experiment}/${dataset}/seed${seed}"
    --wandb-group "${experiment}/${source_experiment}"
    --evaluate-test --real)

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    echo "${cmd[*]}"
    exit 0
fi
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this script with submit.sh from the project root." >&2
    exit 1
fi

source ./cli/utils/utils.sh
output="${results}/${source_experiment}/${dataset}/seed${seed}"
if [[ -f "${output}/summary.json" ]]; then
    log_info "Already complete, skipping: ${output}"
    exit 0
fi
load_env_vars
export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export NUMBA_NUM_THREADS="$OMP_NUM_THREADS"
export MPLBACKEND=Agg
log_info "$(log_slurm_info)"
"${cmd[@]}"
log_info "Downstream task completed."
echo "[$(get_timestamp)] Done" >"$(get_done_file "$experiment")"
