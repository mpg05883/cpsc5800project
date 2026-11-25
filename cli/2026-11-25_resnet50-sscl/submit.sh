#!/bin/bash
# Submit from the repository root with the log directory ready.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
source "${ROOT_DIR}/cli/utils/utils.sh"
cd "$ROOT_DIR"
mkdir -p experiments/2026-11-25_resnet50-sscl/logs
sbatch "${SCRIPT_DIR}/run.sh" "$@"
