#!/bin/bash
#
# Fetch the two RGB archives on a YCRC transfer node, then extract EuroSAT
# on a compute node. Neither action runs without an explicit argument.
#
# Usage from the project root:
#   bash cli/utils/download_image_datasets.sh fetch
#   bash cli/utils/download_image_datasets.sh prepare
#   bash cli/utils/download_image_datasets.sh fetch --data-root /path/to/data

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
source "${SCRIPT_DIR}/utils.sh"

usage() {
    echo "Usage: $0 {fetch|prepare} [--data-root PATH]"
}

if [[ $# -eq 0 || "$1" == --help || "$1" == -h ]]; then
    usage
    exit 0
fi

action="$1"
shift
DATA_ROOT="${ROOT_DIR}/data"
if [[ $# -eq 2 && "$1" == --data-root ]]; then
    DATA_ROOT="$2"
elif [[ $# -ne 0 ]]; then
    usage >&2
    exit 2
fi

EUROSAT_URL="https://huggingface.co/datasets/torchgeo/eurosat/resolve/c877bcd43f099cd0196738f714544e355477f3fd/EuroSAT.zip"
PATHMNIST_URL="https://zenodo.org/records/10519652/files/pathmnist_64.npz?download=1"
EUROSAT_MD5="c8fa014336c82ac7804f0398fcb19387"
PATHMNIST_MD5="55aa9c1e0525abe5a6b9d8343a507616"
EUROSAT_ARCHIVE="${DATA_ROOT}/eurosat/EuroSAT.zip"
PATHMNIST_ARCHIVE="${DATA_ROOT}/pathmnist/pathmnist_64.npz"

checksum_matches() {
    local path="$1" expected="$2" digest
    [[ -f "$path" ]] || return 1
    if command -v md5sum >/dev/null 2>&1; then
        digest="$(md5sum "$path")" || return 1
        digest="${digest%% *}"
    elif command -v md5 >/dev/null 2>&1; then
        digest="$(md5 -q "$path")" || return 1
    else
        log_error "md5sum or md5 is required."
        return 1
    fi
    [[ "$digest" == "$expected" ]]
}

require_checksum() {
    local path="$1" expected="$2"
    if ! checksum_matches "$path" "$expected"; then
        log_error "Missing file or checksum mismatch: ${path}"
        return 1
    fi
    log_info "Verified ${path}"
}

fetch_archive() {
    local url="$1" destination="$2" checksum="$3"
    local partial="${destination}.part"
    if [[ -e "$destination" ]]; then
        require_checksum "$destination" "$checksum"
        return
    fi

    mkdir -p "$(dirname "$destination")"
    if ! checksum_matches "$partial" "$checksum"; then
        log_info "Downloading ${destination}"
        curl --fail --location --silent --show-error \
            --retry 3 --retry-delay 5 --continue-at - \
            --output "$partial" "$url"
    fi
    require_checksum "$partial" "$checksum"
    mv -n "$partial" "$destination"
    require_checksum "$destination" "$checksum"
}

image_count() {
    find "$1" -type f -iname '*.jpg' | wc -l | tr -d '[:space:]'
}

prepare_eurosat() {
    local image_dir="${DATA_ROOT}/eurosat/2750" stage
    if [[ -d "$image_dir" ]]; then
        if [[ "$(image_count "$image_dir")" != 27000 ]]; then
            log_error "Existing EuroSAT folder is incomplete: ${image_dir}"
            log_error "Preserve or move that folder before extracting again."
            return 1
        fi
        log_info "EuroSAT is already extracted (27,000 JPEGs)."
        return
    fi
    require_checksum "$EUROSAT_ARCHIVE" "$EUROSAT_MD5"
    stage="$(mktemp -d "${DATA_ROOT}/eurosat/.extract.XXXXXX")"
    log_info "Extracting EuroSAT into ${stage}"
    unzip -q "$EUROSAT_ARCHIVE" -d "$stage"
    if [[ ! -d "${stage}/2750" ]] || \
        [[ "$(image_count "${stage}/2750")" != 27000 ]]; then
        log_error "EuroSAT extraction has the wrong layout or image count."
        return 1
    fi
    if [[ -e "$image_dir" ]]; then
        log_error "EuroSAT destination appeared during extraction."
        return 1
    fi
    mv "${stage}/2750" "$image_dir"
    rmdir "$stage" 2>/dev/null || log_info "Archive metadata remains there."
    log_info "EuroSAT is ready at ${image_dir}"
}

case "$action" in
    fetch)
        fetch_archive "$EUROSAT_URL" "$EUROSAT_ARCHIVE" "$EUROSAT_MD5"
        fetch_archive "$PATHMNIST_URL" "$PATHMNIST_ARCHIVE" "$PATHMNIST_MD5"
        log_info "Both dataset archives are verified. Ready for preparation."
        ;;
    prepare)
        require_checksum "$PATHMNIST_ARCHIVE" "$PATHMNIST_MD5"
        prepare_eurosat
        log_info "Both datasets are ready."
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac
