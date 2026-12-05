#!/usr/bin/env bash
# Item 4: text-temperature test on the fast suite (validation clips), base and v7.
# 0.8 = the model's default (temp_text 0.8, top_k_text 250); audio temperature unchanged.
#   srun --jobid=<job> --overlap bash cluster/temp_test.sh   (detached; log on SSD)
set -uo pipefail
SSD="/mnt/localssd/$USER"
exec >> "$SSD/fast_suite/temp_test.log" 2>&1
F="$HOME/sarvam_v7/lora_finetuning/cluster/fs_run.sh"
M="$SSD/lora_runs/sarvam_v7/v7/eval_models"
for T in 0.8 0.6 0.4; do
  for NAME in base step_00002550; do
    tag=$([ "$NAME" = base ] && echo base || echo v7)
    echo "=== $tag temp_text $T ($(date +%T))"
    bash "$F" gen "$M/$NAME" "$SSD/fast_suite/${tag}_t${T}.jsonl" --temp-text "$T" || echo "FAILED $tag $T"
  done
done
echo "TEMP TEST GEN DONE $(date +%T)"
