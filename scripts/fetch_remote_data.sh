#!/usr/bin/env bash
# Fetch one (or all) remote-data subdirectories from the Aston Nandi cluster.
#
# Usage:
#     bash scripts/fetch_remote_data.sh                    # everything (~1.2 GB)
#     bash scripts/fetch_remote_data.sh <subdir>           # one subdir only
#     bash scripts/fetch_remote_data.sh --list             # show subdirs + sizes
#     bash scripts/fetch_remote_data.sh --dry-run <subdir> # rsync -n preview
#
# Reads from:    fengf1@nandi.campus.aston.ac.uk:<remote_path>/
# Writes to:     ./_remote_data/<subdir>/
#
# Requires SSH key auth to Nandi already set up (see docs/REMOTE_DATA.md).
#
# This script is idempotent: rsync -av --delete keeps the local cache in
# lockstep with the remote authoritative copy. Re-run after any new cluster
# sweep finishes.

set -euo pipefail

NANDI_HOST="${NANDI_HOST:-nandi.campus.aston.ac.uk}"
NANDI_USER="${NANDI_USER:-fengf1}"
ONLINE_CAL_REMOTE="${ONLINE_CAL_REMOTE:-online_calibration/outputs}"
PIN_MOTION_REMOTE="${PIN_MOTION_REMOTE:-PIN_code/pose_generate/outputs}"

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOCAL_CACHE="${REPO_ROOT}/_remote_data"

# (subdir, remote_path) pairs. Keep this table in sync with docs/REMOTE_DATA.md.
declare -a SUBDIRS=(
    "clem_sigma_sweep            ${ONLINE_CAL_REMOTE}/clem_sigma_sweep"
    "clem_sigma_sweep_mnist      ${ONLINE_CAL_REMOTE}/clem_sigma_sweep_mnist"
    "reck_s23sidecar_fashion     ${ONLINE_CAL_REMOTE}/reck_s23sidecar_fashion"
    "clem_n25_fashion_s23        ${ONLINE_CAL_REMOTE}/clem_n25_fashion_s23"
    "clem_fashion_bayes_vs_map   ${ONLINE_CAL_REMOTE}/bayes_vs_map"
    "pin_motion_v2_section25_W50 ${PIN_MOTION_REMOTE}/section25_W50"
    "pin_motion_v2_eps_scan      ${PIN_MOTION_REMOTE}/eps_scan"
    "pin_motion_v2_K_sweep       ${PIN_MOTION_REMOTE}/K_sweep"
)

# ---------------------------------------------------------------------------
# Argument handling
# ---------------------------------------------------------------------------

DRY_RUN_FLAG=""
TARGET=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --list)
            printf '%-32s %s\n' "Local subdir" "Remote path"
            printf '%-32s %s\n' "------------" "-----------"
            for entry in "${SUBDIRS[@]}"; do
                read -r subdir remote <<< "$entry"
                printf '%-32s %s\n' "$subdir" "${NANDI_USER}@${NANDI_HOST}:${remote}"
            done
            exit 0
            ;;
        --dry-run|-n)
            DRY_RUN_FLAG="-n"
            shift
            ;;
        -h|--help)
            sed -n '2,18p' "$0"
            exit 0
            ;;
        *)
            TARGET="$1"
            shift
            ;;
    esac
done

# ---------------------------------------------------------------------------
# Per-subdir fetch
# ---------------------------------------------------------------------------

fetch_subdir() {
    local subdir="$1" remote="$2"
    local dst="${LOCAL_CACHE}/${subdir}"
    mkdir -p "$dst"
    echo ">> rsync ${DRY_RUN_FLAG:+(dry run) }${NANDI_USER}@${NANDI_HOST}:${remote}/  ->  ${dst}/"
    rsync -av --delete --partial $DRY_RUN_FLAG \
        "${NANDI_USER}@${NANDI_HOST}:${remote}/" \
        "${dst}/"
}

if [[ -z "$TARGET" ]]; then
    echo "Fetching all $(printf '%s\n' "${SUBDIRS[@]}" | wc -l | tr -d ' ') subdirectories ..."
    for entry in "${SUBDIRS[@]}"; do
        read -r subdir remote <<< "$entry"
        fetch_subdir "$subdir" "$remote"
    done
else
    matched=0
    for entry in "${SUBDIRS[@]}"; do
        read -r subdir remote <<< "$entry"
        if [[ "$subdir" == "$TARGET" ]]; then
            fetch_subdir "$subdir" "$remote"
            matched=1
            break
        fi
    done
    if [[ "$matched" -eq 0 ]]; then
        echo "ERROR: unknown subdirectory '$TARGET'." >&2
        echo "       Run with --list to see available subdirectories." >&2
        exit 1
    fi
fi

echo
echo "Done. Cache size:"
du -sh "${LOCAL_CACHE}" 2>/dev/null || true
