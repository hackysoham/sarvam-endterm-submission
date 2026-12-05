#!/usr/bin/env bash
# After all 6 per-part generations finish (GPU idle during scoring), generate x0.65 at audio temp 0.6 and 0.7. Validation only.
SSD=/mnt/localssd/$USER; S=$SSD/fast_suite; L=$SSD/temp_lane.log
cd ~/sarvam_v7/lora_finetuning; export FAST_SUITE_FILE=$S/suite_val_full.jsonl TMPDIR=$SSD/tmp PYTHONPYCACHEPREFIX=$SSD/pycache
M=$SSD/lora_runs/sarvam_v7/v9_full/eval_models/v9s1500_x065; PY=~/venvs/sarvam-lora/bin/python
for r in pt_text040 pt_dep040 pt_top040 pt_text100 pt_dep100 pt_seed2; do
  until grep -q "FAST SUITE GEN DONE" $S/$r.gen.log 2>/dev/null; do sleep 60; done; done
echo "[$(date +%T)] start temp runs" >> $L
for t in 060 070; do
  $PY cluster/fast_suite.py gen $M $S/x065_ta$t.jsonl --temp-audio 0.${t:1:1} --seed-offset 0 --save-audio $S/audio_x065_ta$t > $S/x065_ta$t.gen.log 2>&1 &
done; wait
echo "[$(date +%T)] === TEMP GEN DONE" >> $L
