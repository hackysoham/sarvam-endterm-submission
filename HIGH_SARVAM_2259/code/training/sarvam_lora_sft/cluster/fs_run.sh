#!/usr/bin/env bash
# Run fast_suite.py on the GPU node with the eval venv and SSD-only caches.
#   srun --jobid=<job> --overlap bash cluster/fs_run.sh <fast_suite args...>
set -euo pipefail
SSD="/mnt/localssd/$USER"
cd "$HOME/sarvam_v7/lora_finetuning"
export HF_HOME="$SSD/eval_cache" TMPDIR="$SSD/tmp" XDG_CACHE_HOME="$SSD/xdg/cache" TORCH_HOME="$SSD/torch" \
  TRITON_CACHE_DIR="$SSD/triton" TORCHINDUCTOR_CACHE_DIR="$SSD/inductor" PYTHONPYCACHEPREFIX="$SSD/pycache" \
  MPLCONFIGDIR="$SSD/mpl" NUMBA_CACHE_DIR="$SSD/numba" CUDA_CACHE_PATH="$SSD/cuda" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
mkdir -p "$SSD/fast_suite"
exec evaluation/.venv/bin/python cluster/fast_suite.py "$@"
