#!/usr/bin/env bash
SSD=/mnt/localssd/$USER; S=$SSD/fast_suite; L=$SSD/temp_score.log
cd ~/sarvam_v7/lora_finetuning; export FAST_SUITE_FILE=$S/suite_val_full.jsonl TMPDIR=$SSD/tmp PYTHONPYCACHEPREFIX=$SSD/pycache
echo "[$(date +%T)] start" >> $L
$SSD/eval_venv/bin/python cluster/dns_dirs.py 300 $S/audio_pt_seed2 $S/audio_x065_ta060 $S/audio_x065_ta070 > $S/temp_dnsmos.txt 2>>$L &
~/venvs/gate0/bin/python cluster/fast_suite.py score $S/sweep_x065.jsonl $S/pt_seed2.jsonl $S/x065_ta060.jsonl $S/x065_ta070.jsonl --metricx --out $S/temp_score.json > $S/temp_score.txt 2>>$L
wait; echo "[$(date +%T)] === TEMP SCORE DONE" >> $L
