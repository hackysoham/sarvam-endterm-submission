#!/usr/bin/env bash
# GPU-node wrapper for part_round.py (no prompts; LLM keys copied in memory from the running x065 scorer).
#   setsid nohup srun --jobid=7147 --overlap bash cluster/part_round.sh > /dev/null 2>&1 &
SSD="/mnt/localssd/$USER"
exec >> "$SSD/part_round.out" 2>&1
cd "$HOME/sarvam_v7/lora_finetuning"
export TMPDIR="$SSD/tmp" PYTHONPYCACHEPREFIX="$SSD/pycache"
python3 cluster/part_round.py
