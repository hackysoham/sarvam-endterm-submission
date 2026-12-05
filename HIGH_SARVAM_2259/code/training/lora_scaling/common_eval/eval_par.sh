#!/usr/bin/env bash
# GPU-node wrapper for eval_par.py. No secrets asked (copied in memory from eval_live's running pass).
#   setsid nohup srun --jobid=6976 --overlap bash cluster/eval_par.sh > /dev/null 2>&1 &
SSD="/mnt/localssd/$USER"
exec >> "$SSD/eval_par_x${SCALE_TAG:-065}.out" 2>&1
cd "$HOME/sarvam_v7/lora_finetuning"
export PATH="$HOME/.local/bin:$PATH"
source ./setup.sh activate
export TMPDIR="$SSD/tmp" PYTHONPYCACHEPREFIX="$SSD/pycache" SCALE_TAG="${SCALE_TAG:-065}"
uv run --no-sync --env-file .env.run python cluster/eval_par.py
