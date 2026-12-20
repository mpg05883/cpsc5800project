#!/bin/bash
# One job, two GPU workers: cross-domain transfer of the SSCL encoders.
# Worker 0 uses GPU 0 and worker 1 uses GPU 1. Each worker loops over its
# (source, target, seed) items in sequence. An item embeds the target
# dataset with the source-adapted encoder, then fits the probes.
#
# Limits and measurements (W&B, finished runs of the multi-seed rerun and
# the seed 42 runs; details in the experiment README):
# - gpu_devel allows 6 h, 2 GPUs, 12 CPUs, 256 GB, and 1 running job.
# - Embedding both encoders on a target: at most 173 s (PathMNIST) and
#   34 s (EuroSAT), from run time minus last epoch time of the SSCL runs.
# - Probes (all 4 variants, 4 CPUs): at most 3927 s (PathMNIST) and
#   765 s (EuroSAT). This job fits only 2 variants, so the bound is safe.
# - Longest worker: 3 PathMNIST items = 3 x (173 + 3927) s = 12300 s
#   (3 h 25 min). With 20% margin: 14760 s = 4 h 6 min. Limit: 4 h 10 min.
# - Peak main-process memory: 6.43 GB (SSCL PathMNIST) and 6.15 GB
#   (probes, PathMNIST). 2 workers: 12.9 GB. Limit: 40G, which also
#   covers data loader processes (not measured in W&B).
#
# Submit with submit.sh from the project root. Tracking is off unless
# REAL=1 is set (that needs approval). With DRY_RUN=1, print the commands.

#SBATCH --job-name=cross-domain-transfer
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=40G
#SBATCH --time=04:10:00
#SBATCH --mail-user=mike.gee@yale.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=experiments/2026-12-19_cross-domain-transfer/logs/%x-%j.out
#SBATCH --error=experiments/2026-12-19_cross-domain-transfer/logs/%x-%j.err

set -euo pipefail
experiment="2026-12-19_cross-domain-transfer"
probe_experiment="2026-12-03_probe-full-labels"
results="experiments/${experiment}/results"
data_root="${DATA_ROOT:-$PWD/data}"
# Seed 42 checkpoints come from the original SSCL jobs. Seeds 43-46 come
# from the multi-seed rerun. Set the roots if the results are elsewhere.
seed42_ckpt="${SEED42_ROOT:-$(dirname "$data_root")/experiments/2026-11-25_resnet50-sscl/results}/checkpoints"
multi_ckpt="${MULTI_SEED_ROOT:-$PWD/experiments/2026-12-15_multi-seed-rerun/results}/checkpoints"

real=()
[[ "${REAL:-0}" == 1 ]] && real=(--real)

# Items are source:target:seed. Worker 0 gets 3 PathMNIST-target items.
# Worker 1 gets 2 PathMNIST-target items and 5 EuroSAT-target items.
worker_items=(
    "eurosat:pathmnist:42 eurosat:pathmnist:43 eurosat:pathmnist:44"
    "eurosat:pathmnist:45 eurosat:pathmnist:46 pathmnist:eurosat:42 pathmnist:eurosat:43 pathmnist:eurosat:44 pathmnist:eurosat:45 pathmnist:eurosat:46"
)

# Set the embedding and probe commands of one item.
build_commands() {
    local source="$1" target="$2" seed="$3"
    name="${source}_to_${target}_seed${seed}"
    embeddings="${results}/embeddings/${name}"
    probes="${results}/probes/${name}"
    extract_cmd=(uv run --locked --no-sync python
        "experiments/${experiment}/extract_embeddings.py"
        --source-dataset "$source" --target-dataset "$target"
        --seed "$seed" --checkpoint-dir "$seed42_ckpt" "$multi_ckpt"
        --data-root "$data_root" --output-dir "$embeddings"
        --device cuda --num-workers 4)
    probe_cmd=(uv run --locked --no-sync python
        "experiments/${probe_experiment}/run.py"
        --embedding-dir "$embeddings" --label-seed "$seed"
        --variants logreg-raw knn-cosine
        --data-root "$data_root" --output-dir "$probes"
        --wandb-group "${experiment}/${probe_experiment}"
        --evaluate-test ${real[@]+"${real[@]}"})
}

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    for worker in 0 1; do
        for item in ${worker_items[worker]}; do
            IFS=: read -r source target seed <<<"$item"
            build_commands "$source" "$target" "$seed"
            echo "[gpu ${worker}] ${extract_cmd[*]}"
            echo "[gpu ${worker}] ${probe_cmd[*]}"
        done
    done
    exit 0
fi
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this script with submit.sh from the project root." >&2
    exit 1
fi

source ./cli/utils/utils.sh

# Move a directory without summary.json aside so a retry can recreate it.
# The scripts refuse to write into an existing directory. Nothing is deleted.
move_incomplete_aside() {
    local dir="$1"
    if [[ -d "$dir" && ! -f "${dir}/summary.json" ]]; then
        local aside="${dir}.incomplete-${SLURM_JOB_ID:-manual}"
        log_info "Moving incomplete directory aside: ${dir} -> ${aside}"
        mv "$dir" "$aside"
    fi
}

# Run all items of one worker on one GPU. Stop at the first failure.
run_worker() {
    local gpu="$1"
    shift
    export CUDA_VISIBLE_DEVICES="$gpu"
    export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
    local item source target seed
    for item in "$@"; do
        IFS=: read -r source target seed <<<"$item"
        build_commands "$source" "$target" "$seed"
        if [[ ! -f "${embeddings}/summary.json" ]]; then
            move_incomplete_aside "$embeddings"
            log_info "[gpu ${gpu}] Embedding ${name}"
            "${extract_cmd[@]}"
        fi
        if [[ -f "${probes}/summary.json" ]]; then
            log_info "[gpu ${gpu}] Already complete, skipping: ${name}"
            continue
        fi
        move_incomplete_aside "$probes"
        log_info "[gpu ${gpu}] Probing ${name}"
        "${probe_cmd[@]}"
        log_info "[gpu ${gpu}] Finished ${name}"
    done
}

load_env_vars
export PATH="$HOME/.local/bin:$PATH"
log_info "$(log_slurm_info)"
uv sync --locked

pids=()
for worker in 0 1; do
    # shellcheck disable=SC2086
    run_worker "$worker" ${worker_items[worker]} &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if ((failed)); then
    log_error "A worker failed. See the log above."
    exit 1
fi
log_info "Cross-domain transfer completed."
echo "[$(get_timestamp)] Done" >"$(get_done_file "$experiment")"
