#!/bin/bash
# Print (--dry-run) or submit (--real) all 46 jobs. The 32 downstream
# tasks for seeds 43-46 start only after all 8 SSCL tasks succeed. The 6
# seed 42 tasks use existing embeddings and start at once. --real logs to
# W&B. Set DATA_ROOT if the datasets are not in <repo>/data, and SEED42_ROOT
# if the original SSCL results are not next to DATA_ROOT.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
cd "$ROOT_DIR"
export DATA_ROOT="${DATA_ROOT:-$ROOT_DIR/data}"

case "${1:-}" in
--dry-run)
    for task in {0..7}; do
        DRY_RUN=1 SLURM_ARRAY_TASK_ID=$task bash "${SCRIPT_DIR}/sscl.sh"
    done
    for task in {0..37}; do
        DRY_RUN=1 SLURM_ARRAY_TASK_ID=$task bash "${SCRIPT_DIR}/downstream.sh"
    done
    ;;
--real)
    if [[ ! -d "$DATA_ROOT" ]]; then
        echo "DATA_ROOT is not a directory: $DATA_ROOT" >&2
        exit 1
    fi
    seed42_root="${SEED42_ROOT:-$(dirname "$DATA_ROOT")/experiments/2026-11-25_resnet50-sscl/results}"
    for run in eurosat/34779582 pathmnist/34799950; do
        if [[ ! -f "${seed42_root}/${run}/config.json" ]]; then
            echo "Seed 42 embeddings not found: ${seed42_root}/${run}" >&2
            echo "Set SEED42_ROOT to the original SSCL results folder." >&2
            exit 1
        fi
    done
    mkdir -p experiments/2026-12-15_multi-seed-rerun/logs
    seed42_id="$(sbatch --parsable --array=32-37 --time=04:00:00 "${SCRIPT_DIR}/downstream.sh")"
    echo "Seed 42 array: ${seed42_id%%;*}"
    sscl_id="$(sbatch --parsable "${SCRIPT_DIR}/sscl.sh")"
    sscl_id="${sscl_id%%;*}"
    echo "SSCL array: ${sscl_id}"
    dependency=(--dependency="afterok:${sscl_id}" --kill-on-invalid-dep=yes)
    dec1_id="$(sbatch --parsable --array=0-23 --time=04:00:00 \
        "${dependency[@]}" "${SCRIPT_DIR}/downstream.sh")"
    echo "Dec 1 array: ${dec1_id%%;*}"
    dec3_id="$(sbatch --parsable --array=24-31 --time=12:00:00 \
        "${dependency[@]}" "${SCRIPT_DIR}/downstream.sh")"
    echo "Dec 3 array: ${dec3_id%%;*}"
    ;;
*)
    echo "Usage: bash $0 --dry-run | --real" >&2
    exit 2
    ;;
esac
