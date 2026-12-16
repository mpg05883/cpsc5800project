#!/bin/bash
# Print (--dry-run) or submit (--real) all 40 jobs. The 32 downstream
# tasks start only after all 8 SSCL tasks succeed. --real logs to W&B.
# Set DATA_ROOT if the datasets are not in <repo>/data.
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
    for task in {0..31}; do
        DRY_RUN=1 SLURM_ARRAY_TASK_ID=$task bash "${SCRIPT_DIR}/downstream.sh"
    done
    ;;
--real)
    if [[ ! -d "$DATA_ROOT" ]]; then
        echo "DATA_ROOT is not a directory: $DATA_ROOT" >&2
        exit 1
    fi
    mkdir -p experiments/2026-12-15_multi-seed-rerun/logs
    sscl_id="$(sbatch --parsable "${SCRIPT_DIR}/sscl.sh")"
    sscl_id="${sscl_id%%;*}"
    echo "SSCL array: ${sscl_id}"
    down_id="$(sbatch --parsable --dependency="afterok:${sscl_id}" \
        --kill-on-invalid-dep=yes "${SCRIPT_DIR}/downstream.sh")"
    echo "Downstream array: ${down_id%%;*}"
    ;;
*)
    echo "Usage: bash $0 --dry-run | --real" >&2
    exit 2
    ;;
esac
