#!/bin/bash
# Install only the Python environment needed for the image experiments.
# Run this on a compute node or a local machine, not a cluster login node.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
source "${SCRIPT_DIR}/utils.sh"
cd "$ROOT_DIR"

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    log_info "Installing uv in the user tools directory."
    curl -LsSf https://astral.sh/uv/install.sh | UV_NO_MODIFY_PATH=1 sh
fi
uv --version

# Add the user-approved packages only if they are not yet declared.
if ! grep -q '^[[:space:]]*"torchvision' pyproject.toml || \
    ! grep -q '^[[:space:]]*"medmnist' pyproject.toml; then
    log_info "Adding torchvision and medmnist with uv."
    uv add --python 3.12 --no-sync "torchvision>=0.21" "medmnist>=3.0"
fi

log_info "Synchronizing the locked Python 3.12 environment."
uv sync --locked --python 3.12
uv run --locked python -c \
    "import torch, torchvision, medmnist, matplotlib; print('Dataset packages ready')"
