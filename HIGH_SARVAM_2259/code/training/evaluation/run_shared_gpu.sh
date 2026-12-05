#!/usr/bin/env bash
set -Eeuo pipefail

on_error() {
    local status=$?
    printf '[ERROR] S2ST evaluation failed at line %s (exit %s).\n' "$1" "$status" >&2
    exit "$status"
}
trap 'on_error "$LINENO"' ERR

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU_USER="${USER:-$(id -un)}"
CACHE_DIR="${S2ST_CACHE_DIR:-/mnt/localssd/$GPU_USER/s2st_eval_cache}"
GPU_PROFILE="${S2ST_GPU_PROFILE:-large}"
MIN_FREE_GIB="${S2ST_MIN_FREE_GIB:-40}"

if [[ ! -d "/mnt/localssd/$GPU_USER" ]]; then
    printf '[ERROR] /mnt/localssd/%s is unavailable. Run this on interiit-gpu.\n' "$GPU_USER" >&2
    exit 1
fi

mkdir -p "$HOME/tmp" "$CACHE_DIR"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
export HF_HOME="$CACHE_DIR"
export PIP_NO_CACHE_DIR=1

# shellcheck disable=SC1091
source "$HERE/env.sh"

python - "$MIN_FREE_GIB" <<'PY'
import sys
import torch

minimum_free_gib = float(sys.argv[1])
if not torch.cuda.is_available():
    raise SystemExit("[ERROR] CUDA is unavailable. Connect with ssh interiit-gpu.")

name = torch.cuda.get_device_name(0)
if "H100" not in name.upper():
    raise SystemExit(f"[ERROR] Expected the shared H100; found {name!r}.")

free_bytes, total_bytes = torch.cuda.mem_get_info(0)
free_gib, total_gib = free_bytes / 2**30, total_bytes / 2**30
print(f"[INFO] {name}; free VRAM {free_gib:.1f}/{total_gib:.1f} GiB")
if free_gib < minimum_free_gib:
    raise SystemExit(
        f"[ERROR] Need at least {minimum_free_gib:.0f} GiB free for the large profile. "
        "Coordinate with the team; do not kill another user's process."
    )
print("[INFO] Shared GPU: confirm with teammates before starting a large evaluation.")
PY

cd "$HERE"
printf '[INFO] Model cache: %s (node-local scratch; disposable)\n' "$CACHE_DIR"
printf '[INFO] Results: %s/eval_runs (home storage; back up off-cluster)\n' "$HERE"
printf '[INFO] GPU profile: %s\n' "$GPU_PROFILE"

exec python -u run_eval.py \
    --cache-dir "$CACHE_DIR" \
    --gpu-profile "$GPU_PROFILE" \
    "$@"
