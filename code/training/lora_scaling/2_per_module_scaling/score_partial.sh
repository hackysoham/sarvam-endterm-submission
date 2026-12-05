#!/usr/bin/env bash
cd "$HOME/sarvam_v7/lora_finetuning"
S=/mnt/localssd/$USER/fast_suite
bash cluster/fs_run.sh score $S/v9_base.jsonl $S/v9full_s1500.jsonl $S/pft_control.jsonl $S/pft_pft2.jsonl $S/pft_trialB.jsonl --metricx --out $S/pft_partial_score.json > $S/pft_partial_score.txt 2>&1
bash cluster/fs_run.sh qe $S/v9_base.jsonl $S/v9full_s1500.jsonl $S/pft_control.jsonl $S/pft_pft2.jsonl $S/pft_trialB.jsonl > $S/pft_partial_qe.txt 2>&1
grep -E "^run|^v9|^pft|vs v9_base" $S/pft_partial_score.txt
grep -E "QE-MetricX" $S/pft_partial_qe.txt
