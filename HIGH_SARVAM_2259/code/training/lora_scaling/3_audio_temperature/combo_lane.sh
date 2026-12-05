#!/usr/bin/env bash
# dep040 at audio temp 0.6: generate, then score/audio checks vs x0.65 (0.8 and 0.6). Validation only.
SSD=/mnt/localssd/$USER; S=$SSD/fast_suite; L=$SSD/combo.log
cd ~/sarvam_v7/lora_finetuning; export FAST_SUITE_FILE=$S/suite_val_full.jsonl TMPDIR=$SSD/tmp PYTHONPYCACHEPREFIX=$SSD/pycache
NV=$SSD/eval_venv/lib/python3.10/site-packages/nvidia; export LD_LIBRARY_PATH=$NV/cublas/lib:$NV/cudnn/lib:${LD_LIBRARY_PATH:-}
M=$SSD/lora_runs/sarvam_v7/v9_full/eval_models/v9s1500_pt_dep040; E=$SSD/eval_venv/bin/python; R=dep040_ta060
echo "[$(date +%T)] gen" >> $L
~/venvs/sarvam-lora/bin/python cluster/fast_suite.py gen $M $S/$R.jsonl --temp-audio 0.6 --seed-offset 0 --save-audio $S/audio_$R > $S/$R.gen.log 2>&1 || { echo "GEN FAILED" >> $L; exit 1; }
echo "[$(date +%T)] score" >> $L
$E cluster/dns_dirs.py 300 $S/audio_x065_ta060 $S/audio_$R > $S/combo_dnsmos.txt 2>>$L &
$E cluster/fast_suite.py utmos $S/audio_x065_ta060 $S/audio_$R > $S/combo_utmos.txt 2>>$L &
~/venvs/gate0/bin/python cluster/fast_suite.py score $S/sweep_x065.jsonl $S/x065_ta060.jsonl $S/$R.jsonl --metricx --out $S/combo_score.json > $S/combo_score.txt 2>>$L
$E cluster/asr_mx.py x065_ta060:$S/x065_ta060.jsonl:$S/audio_x065_ta060 $R:$S/$R.jsonl:$S/audio_$R > $S/combo_asr_mx.txt 2>>$L
wait; echo "[$(date +%T)] === COMBO DONE" >> $L
