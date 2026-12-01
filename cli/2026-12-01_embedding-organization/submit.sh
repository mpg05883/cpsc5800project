#!/bin/bash
# Submit a CPU representation analysis job after preparing logs.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
source "${ROOT_DIR}/cli/utils/utils.sh"
cd "$ROOT_DIR"
mkdir -p experiments/2026-12-01_embedding-organization/logs
sbatch "${SCRIPT_DIR}/run.sh" "$@"
