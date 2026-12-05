#!/usr/bin/env bash
# v9 full SFT run (user go-ahead 2026-12-01: start as soon as the data is ready).
# Waits for "=== BUILD DONE" in $SSD/v9_build.log (gives up on a build failure), then trains
# configs/variants/v9_full.yaml alone on the GPU. Log: $SSD/v9_full.log; train log: $SSD/v9_full_train.log
# Run detached: setsid nohup srun --jobid=6418 --overlap bash cluster/run_v9_full.sh > /dev/null 2>&1 &
set -uo pipefail
SSD="/mnt/localssd/$USER"
exec >> "$SSD/v9_full.log" 2>&1
cd "$HOME/sarvam_v7/lora_finetuning"
C=configs/variants/v9_full.yaml
echo "[$(date +%T)] waiting for the build"
for i in $(seq 1 600); do
  grep -q "=== BUILD DONE" "$SSD/v9_build.log" 2>/dev/null && break
  if grep -qE "=== (VALIDATE FAILED|PREPARE-TOKENS FAILED|DOWNLOAD INCOMPLETE)|waiter: (fetch incomplete|build reported|timed out)" "$SSD/v9_build.log" 2>/dev/null; then
    echo "[$(date +%T)] build failed: NOT training"; exit 1
  fi
  sleep 60
done
grep -q "=== BUILD DONE" "$SSD/v9_build.log" || { echo "[$(date +%T)] build never finished: NOT training"; exit 1; }
export PATH="$HOME/.local/bin:$PATH"
source ./setup.sh activate
export TMPDIR="$SSD/tmp" XDG_CACHE_HOME="$SSD/xdg/cache" XDG_CONFIG_HOME="$SSD/xdg/config" \
  UV_CACHE_DIR="$SSD/uv" TRITON_CACHE_DIR="$SSD/triton" TORCHINDUCTOR_CACHE_DIR="$SSD/inductor" \
  TORCH_HOME="$SSD/torch" MPLCONFIGDIR="$SSD/mpl" NUMBA_CACHE_DIR="$SSD/numba" CUDA_CACHE_PATH="$SSD/cuda" \
  WANDB_DIR="$SSD/wandb" WANDB_CACHE_DIR="$SSD/wandb/cache" WANDB_CONFIG_DIR="$SSD/wandb/config" \
  PYTHONPYCACHEPREFIX="$SSD/pycache" WANDB_MODE=offline
lora() { uv run --no-sync --env-file .env.run sarvam-lora "$@"; }
mkdir -p "$SSD/wandb"; touch "$SSD/wandb/.v9_full_start"   # marks which offline W&B run is this one
echo "[$(date +%T)] === v9 train start (max_steps $(grep -oP '^  max_steps: \K[0-9]+' $C))"
lora train --config "$C" --learning-rate 3e-5 --no-evaluate > "$SSD/v9_full_train.log" 2>&1 \
  || { echo "[$(date +%T)] === TRAIN FAILED"; tail -n 30 "$SSD/v9_full_train.log"; exit 1; }
echo "[$(date +%T)] === TRAIN DONE"
ls "$SSD/lora_runs/sarvam_v7/v9_full/checkpoints/"
# small, node-independent copies: logs + curves + checkpoint metadata (adapters stay on SSD, backed up later)
mkdir -p "$HOME/sarvam_v7_data/v9/v9_full_logs"
cp -r "$SSD/lora_runs/sarvam_v7/v9_full/logs" "$HOME/sarvam_v7_data/v9/v9_full_logs/" 2>/dev/null
cp "$SSD/lora_runs/sarvam_v7/v9_full/checkpoints/best_validation.json" "$HOME/sarvam_v7_data/v9/v9_full_logs/" 2>/dev/null
# offline W&B run (synced to W&B later with the user's key); copied to HOME so a node change cannot lose it
find "$SSD/wandb" -maxdepth 2 -type d -name 'offline-run-*' -newer "$SSD/wandb/.v9_full_start" \
  -exec cp -r {} "$HOME/sarvam_v7_data/v9/v9_full_logs/" \;
ls -d "$HOME/sarvam_v7_data/v9/v9_full_logs/"offline-run-* 2>/dev/null || echo "no offline W&B run found"
du -sh "$HOME/sarvam_v7_data/v9/v9_full_logs"
echo "[$(date +%T)] === V9 FULL DONE"
