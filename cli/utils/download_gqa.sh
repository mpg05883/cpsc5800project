#!/bin/bash
#
# Download the GQA dataset into data/gqa/, unzip each archive, and delete the
# zip. A marker file records each finished component, so a rerun skips it.
#
# Components (about 75 GB in total):
#   sceneGraphs     42.7 MB
#   questions1.2     1.4 GB
#   images          20.3 GB
#   objectFeatures  21.4 GB
#   spatialFeatures 32.1 GB
#
# Source: https://cs.stanford.edu/people/dorarad/gqa/download.html
#
# Usage from the project's root directory:
#   ./cli/utils/download_gqa.sh                    # all components
#   ./cli/utils/download_gqa.sh sceneGraphs images # only the named ones

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
source "${SCRIPT_DIR}/utils.sh"

BASE_URL="https://downloads.cs.stanford.edu/nlp/data/gqa"
GQA_DIR="${ROOT_DIR}/data/gqa"

# Download one zip, unzip it into GQA_DIR, delete the zip, and write a marker.
#
# Arguments:
# - $1: Component name. Also the zip name without ".zip".
download_and_extract() {
    local name="$1"
    local url="${BASE_URL}/${name}.zip"
    local zip_file="${GQA_DIR}/${name}.zip"
    local marker="${GQA_DIR}/.${name}.extracted"

    if [[ -f "$marker" ]]; then
        log_info "Skipping ${name}: already extracted."
        return 0
    fi

    log_info "Downloading ${url}"
    curl -fL -C - --retry 5 --retry-delay 10 -o "$zip_file" "$url"

    log_info "Extracting ${zip_file}"
    unzip -q -o "$zip_file" -d "$GQA_DIR"

    rm "$zip_file"
    touch "$marker"
    log_info "Finished ${name}."
}

for tool in curl unzip; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        log_error "${tool} is required but not on PATH."
        exit 1
    fi
done

mkdir -p "$GQA_DIR"
log_info "Destination: ${GQA_DIR}"
log_info "Disk space (need about 75 GB plus the largest zip, 32 GB):"
df -h "$GQA_DIR"

if [[ $# -gt 0 ]]; then
    COMPONENTS=("$@")
else
    COMPONENTS=(
        sceneGraphs questions1.2 images objectFeatures spatialFeatures
    )
fi

for component in "${COMPONENTS[@]}"; do
    download_and_extract "$component"
done

log_info "GQA download complete."
