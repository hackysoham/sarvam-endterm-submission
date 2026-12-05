#!/usr/bin/env bash
# UTMOS + Whisper-transcript MetricX for the 6 per-part runs now, then the 2 temperature runs. Validation only.
SSD=/mnt/localssd/$USER; S=$SSD/fast_suite; L=$SSD/audio_fix.log
cd ~/sarvam_v7/lora_finetuning; export FAST_SUITE_FILE=$S/suite_val_full.jsonl TMPDIR=$SSD/tmp PYTHONPYCACHEPREFIX=$SSD/pycache
NV=$SSD/eval_venv/lib/python3.10/site-packages/nvidia
export LD_LIBRARY_PATH=$NV/cublas/lib:$NV/cudnn/lib:${LD_LIBRARY_PATH:-}
go() { D=""; A=""; for r in "$@"; do D="$D $S/audio_$r"; A="$A $r:$S/$r.jsonl:$S/audio_$r"; done
  echo "[$(date +%T)] runs: $*" >> $L
  ~/venvs/sarvam-lora/bin/python cluster/fast_suite.py utmos $D >> $S/fix_utmos.txt 2>>$L
  $SSD/eval_venv/bin/python cluster/asr_mx.py $A >> $S/fix_asr_mx.txt 2>>$L; }
go pt_seed2 pt_text040 pt_text100 pt_dep040 pt_dep100 pt_top040
until grep -q "TEMP GEN DONE" $SSD/temp_lane.log 2>/dev/null && [ $(grep -c "TEMP GEN DONE" $SSD/temp_lane.log) -ge 2 ]; do sleep 60; done
go pt_seed2 x065_ta060 x065_ta070
echo "[$(date +%T)] === AUDIO FIX DONE" >> $L
