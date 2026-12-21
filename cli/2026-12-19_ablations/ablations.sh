#!/bin/bash
# One job, two workers: the EuroSAT ablations of the SSCL experiment on the
# Bouchet gpu_devel partition (6 h, 2 GPUs, 12 CPUs, 256 GB, 1 running job
# per user). Worker 0 uses GPU 0 and worker 1 uses GPU 1. Each worker runs
# its variants one after another. For each variant a worker trains SSCL
# and then fits the main-table probes on the new embeddings. All runs use
# training seed SEED (default 42), label seed SEED and split seed 42. For
# seed 42 the unchanged config is the existing seed 42 run of
# 2026-11-25_resnet50-sscl. For seeds 43-46 it is the multi-seed rerun.
# One job runs one seed, so two seeds do not fit in the 6 h limit. Other
# seeds write to results/seed<SEED>/. Seed 42 keeps results/.
# DATASET=pathmnist runs the same variants on PathMNIST and writes to
# results/pathmnist/. Submit that with ablations_pathmnist.sh, which holds
# the header it needs (gpu partition, 2 GPUs, about 23.5 h).
#
# Time limit, from W&B (EuroSAT, 20 epochs; see the experiment README):
#   SSCL 3,279 s per 20 epochs (mean of seeds 43-46), so 164 s per epoch.
#   Probes 765 s per run (largest measured, seed 42), used for 2 variants.
#   Worker 1 is the longest: 3.5 SSCL runs (11,477 s) + 4 probe runs
#   (3,060 s) = 14,537 s. Plus 20 percent = 17,444 s = 04:51:00.
# Memory, from W&B (peak process RSS): SSCL 2,650 MB, probes 1,838 MB. Two
# workers need 5,300 MB. DataLoader workers are not in that number, so the
# bound is 2 x (1 + 6) x 2,650 MB = 37.1 GB. Plus 20 percent = 48 GB.
#
# Print the commands without running them:
#   DRY_RUN=1 bash cli/2026-12-19_ablations/ablations.sh
# Submit with online W&B tracking (needs approval): REAL=1 sbatch <this file>
# Another seed: SEED=43 REAL=1 sbatch <this file>   (sbatch exports the env)
# Dev run: trains each variant for 1 epoch on 64 images, skips the probes,
# never logs to W&B and writes to results-dev/. It takes minutes:
#   DEV=1 sbatch --time=00:30:00 <this file>

#SBATCH --job-name=ablations
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=04:51:00
#SBATCH --mail-user=mike.gee@yale.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=experiments/2026-12-19_ablations/logs/%x-%j.out
#SBATCH --error=experiments/2026-12-19_ablations/logs/%x-%j.err

set -euo pipefail
experiment="2026-12-19_ablations"
sscl_experiment="2026-11-25_resnet50-sscl"
probe_experiment="2026-12-03_probe-full-labels"
dataset="${DATASET:-eurosat}"
if [[ "$dataset" != eurosat && "$dataset" != pathmnist ]]; then
    echo "DATASET must be eurosat or pathmnist, got: ${dataset}" >&2
    exit 1
fi
seed="${SEED:-42}"
if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
    echo "SEED must be a non-negative integer, got: ${seed}" >&2
    exit 1
fi
loader_workers=6

# Variant name -> extra SSCL flags. The unchanged config is not rerun.
declare -A variant_flags=(
    [aug-crop-only]="--augmentation crop-only"
    [aug-no-blur]="--augmentation no-blur"
    [aug-no-jitter]="--augmentation no-jitter"
    [ep5]="--epochs 5"
    [ep10]="--epochs 10"
    [temp0.1]="--temperature 0.1"
    [temp0.5]="--temperature 0.5"
    [enc-v1]="--weights v1"
)
# Variants of each worker, balanced by cost: 3.25 and 3.5 SSCL runs.
# WORKER0_VARIANTS and WORKER1_VARIANTS override them (space separated).
worker_variants=(
    "${WORKER0_VARIANTS:-aug-crop-only aug-no-blur aug-no-jitter ep5}"
    "${WORKER1_VARIANTS:-temp0.1 temp0.5 enc-v1 ep10}"
)
# An unknown name would silently run the default configuration.
for variant in ${worker_variants[0]} ${worker_variants[1]}; do
    if [[ -z "${variant_flags[$variant]+x}" ]]; then
        echo "Unknown variant: ${variant}" >&2
        exit 1
    fi
done

data_root="${DATA_ROOT:-$PWD/data}"
results="experiments/${experiment}/results"
if [[ "$dataset" != eurosat ]]; then
    results="${results}/${dataset}"
fi
if [[ "$seed" != 42 ]]; then
    results="${results}/seed${seed}"
fi
real=()
dev_flags=()
if [[ "${DEV:-0}" == 1 ]]; then
    # Last flags win in argparse, so these override --epochs of a variant.
    results="experiments/${experiment}/results-dev"
    dev_flags=(--epochs 1 --limit-images 64)
elif [[ "${REAL:-0}" == 1 ]]; then
    real=(--real)
fi

# Print the SSCL command (stage "sscl") or the probe command ("probes").
build_cmd() {
    local stage="$1" variant="$2"
    if [[ "$stage" == sscl ]]; then
        # shellcheck disable=SC2086
        echo uv run --locked --no-sync python \
            "experiments/${sscl_experiment}/run.py" \
            --dataset "$dataset" --seed "$seed" --split-seed 42 \
            --device cuda --num-workers "$loader_workers" \
            --data-root "$data_root" \
            --output-dir "${results}/sscl/${variant}" \
            --checkpoint-dir "${results}/checkpoints" \
            --wandb-group "${experiment}/${sscl_experiment}" \
            ${variant_flags[$variant]} ${dev_flags[@]+"${dev_flags[@]}"} \
            ${real[@]+"${real[@]}"}
    else
        echo uv run --locked --no-sync python \
            "experiments/${probe_experiment}/run.py" \
            --embedding-dir "${results}/sscl/${variant}" \
            --label-seed "$seed" --variants logreg-raw knn-cosine \
            --data-root "$data_root" \
            --output-dir "${results}/probes/${variant}" \
            --wandb-group "${experiment}/${probe_experiment}" \
            --evaluate-test ${real[@]+"${real[@]}"}
    fi
}

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    for gpu in 0 1; do
        for variant in ${worker_variants[$gpu]}; do
            echo "# worker ${gpu}: ${variant}"
            echo "CUDA_VISIBLE_DEVICES=${gpu} $(build_cmd sscl "$variant")"
            if [[ "${DEV:-0}" != 1 ]]; then
                echo "CUDA_VISIBLE_DEVICES=${gpu} $(build_cmd probes "$variant")"
            fi
        done
    done
    exit 0
fi
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this script with sbatch from the project root." >&2
    exit 1
fi

source ./cli/utils/utils.sh
load_env_vars
export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS="$loader_workers"
export OPENBLAS_NUM_THREADS="$loader_workers"
export MKL_NUM_THREADS="$loader_workers"
export MPLBACKEND=Agg
log_info "$(log_slurm_info)"
log_info "Real tracking: ${REAL:-0}. Dev: ${DEV:-0}. Seed: ${seed}."
# Sync once, so the two workers do not race to build the environment.
uv sync --locked

# Run one command unless its output directory holds a finished run. A
# partial directory from an earlier attempt moves aside, because run.py
# refuses to write into an existing directory.
run_stage() {
    local stage="$1" variant="$2"
    local dir="${results}/${stage}/${variant}"
    if [[ -f "${dir}/summary.json" ]]; then
        log_info "Already complete, skipping: ${dir}"
        return 0
    fi
    if [[ -e "$dir" ]]; then
        mv "$dir" "${dir}.incomplete-${SLURM_JOB_ID}"
    fi
    # run.py also refuses to overwrite the checkpoints of a failed attempt.
    if [[ "$stage" == sscl ]]; then
        local ckpt
        for ckpt in "${results}"/checkpoints/*_"${variant}".pt; do
            [[ -e "$ckpt" ]] && mv "$ckpt" "${ckpt}.incomplete-${SLURM_JOB_ID}"
        done
    fi
    log_info "Start ${stage}: ${variant}"
    $(build_cmd "$stage" "$variant")
}

run_worker() {
    local gpu="$1" variant status=0
    export CUDA_VISIBLE_DEVICES="$gpu"
    for variant in ${worker_variants[$gpu]}; do
        # Probes need complete embeddings, so the dev run skips them.
        if run_stage sscl "$variant" &&
            { [[ "${DEV:-0}" == 1 ]] || run_stage probes "$variant"; }; then
            log_info "Finished variant: ${variant}"
        else
            log_error "Variant failed: ${variant}"
            status=1
        fi
    done
    return "$status"
}

mkdir -p "experiments/${experiment}/logs"
pids=()
for gpu in 0 1; do
    log="experiments/${experiment}/logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}-gpu${gpu}.log"
    run_worker "$gpu" >"$log" 2>&1 &
    pids+=($!)
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if [[ "$failed" -ne 0 ]]; then
    log_error "At least one variant failed. See the per-GPU logs."
    exit 1
fi
log_info "Both workers completed."
echo "[$(get_timestamp)] Done" >"$(get_done_file "$experiment")"
