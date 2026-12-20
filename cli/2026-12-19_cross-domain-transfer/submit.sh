#!/bin/bash
# Check or submit the cross-domain transfer job from the project root.
#   --dry-run    print the 20 commands (10 items x 2 steps)
#   --test-only  ask Slurm to validate the job and estimate its start
#   --submit     submit the job (REAL=1 turns on W&B tracking)
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
cd "$ROOT_DIR"

case "${1:-}" in
--dry-run)
    DRY_RUN=1 bash "${SCRIPT_DIR}/transfer.sh"
    ;;
--test-only)
    mkdir -p experiments/2026-12-19_cross-domain-transfer/logs
    sbatch --test-only "${SCRIPT_DIR}/transfer.sh"
    ;;
--submit)
    mkdir -p experiments/2026-12-19_cross-domain-transfer/logs
    sbatch "${SCRIPT_DIR}/transfer.sh"
    ;;
*)
    echo "Usage: bash $0 --dry-run | --test-only | --submit" >&2
    exit 2
    ;;
esac
