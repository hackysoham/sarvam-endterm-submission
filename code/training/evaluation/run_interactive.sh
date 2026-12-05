#!/usr/bin/env bash
# Compatibility alias: run directly inside the team's existing GPU allocation.
# This script intentionally does not call srun or request another Slurm job.
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$HERE/run_shared_gpu.sh" "$@"
