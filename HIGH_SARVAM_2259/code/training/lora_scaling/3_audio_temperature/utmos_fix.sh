#!/usr/bin/env bash
SSD=/mnt/localssd/$USER; S=$SSD/fast_suite; L=$SSD/utmos_fix.log
cd ~/sarvam_v7/lora_finetuning; export FAST_SUITE_FILE=$S/suite_val_full.jsonl TMPDIR=$SSD/tmp PYTHONPYCACHEPREFIX=$SSD/pycache
P=$SSD/eval_venv/bin/python
u() { D=""; for r in "$@"; do D="$D $S/audio_$r"; done; $P cluster/fast_suite.py utmos $D >> $S/fix_utmos2.txt 2>>$L; }
u pt_seed2 pt_text040 pt_text100 pt_dep040 pt_dep100 pt_top040
until [ $(grep -c "TEMP GEN DONE" $SSD/temp_lane.log 2>/dev/null) -ge 2 ]; do sleep 60; done
u pt_seed2 x065_ta060 x065_ta070
echo "[$(date +%T)] === UTMOS FIX DONE" >> $L
