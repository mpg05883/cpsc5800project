#!/bin/bash
# Submit the image EDA job from the project root with its log directory ready.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
source "${ROOT_DIR}/cli/utils/utils.sh"
cd "$ROOT_DIR"
mkdir -p experiments/2026-11-24_image-datasets-eda/logs
sbatch "${SCRIPT_DIR}/run.sh" "$@"
