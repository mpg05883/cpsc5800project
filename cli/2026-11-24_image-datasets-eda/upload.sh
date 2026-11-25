#!/bin/bash
# Copy this EDA workflow into an existing Misha project from a Mac.
# Authenticate through SSH and Duo in your own terminal.

set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "Usage: $0 YOUR_NETID" >&2
    exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
source "${ROOT_DIR}/cli/utils/utils.sh"
cd "$ROOT_DIR"

experiment="2026-11-24_image-datasets-eda"
destination="$1@transfer-misha.ycrc.yale.edu:~/cpsc5800project/"

# Do not overwrite an existing remote source file or transfer local data.
rsync -avR --ignore-existing --exclude-from=.gitignore --exclude='.git*' \
    cli/utils/download_image_datasets.sh \
    cli/utils/setup_image_environment.sh \
    "cli/${experiment}/" \
    "experiments/${experiment}/" \
    notes/writeups/image-datasets-eda.md \
    src/cpsc5800project/data/__main__.py \
    src/cpsc5800project/data/eda.py \
    src/cpsc5800project/data/eurosat.py \
    src/cpsc5800project/data/image_classification.py \
    src/cpsc5800project/data/pathmnist.py \
    src/cpsc5800project/data/splits.py \
    tests/cpsc5800project/data/test_eda.py \
    tests/cpsc5800project/data/test_image_classification_integration.py \
    tests/cpsc5800project/data/test_splits.py \
    "$destination"

log_info "The image dataset workflow is available on Misha."
