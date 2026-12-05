#!/usr/bin/env bash
# Relaunch the per-part round on job 7238 (job 7177 was cancelled). Clears the partial try-1 outputs first.
cd ~/sarvam_v7/lora_finetuning
sed -i 's/\r$//' cluster/part_round.py cluster/part_round.sh
srun --jobid=7238 --overlap bash -c 'S=/mnt/localssd/$USER/fast_suite; ls -d $S/pt_* $S/audio_pt_* 2>/dev/null; rm -rf $S/pt_*.jsonl $S/pt_*.gen.log $S/pt_*.meta.json $S/audio_pt_*; mv -f /mnt/localssd/$USER/part_round.log /mnt/localssd/$USER/part_round_try1.log 2>/dev/null; cd ~/sarvam_v7/lora_finetuning && ~/venvs/sarvam-lora/bin/python -m py_compile cluster/part_round.py && echo READY' | tee /dev/stderr | grep -q READY || { echo "check FAILED"; exit 1; }
setsid nohup srun --jobid=7238 --overlap bash cluster/part_round.sh > /dev/null 2>&1 < /dev/null &
sleep 90
srun --jobid=7238 --overlap bash -c 'cat /mnt/localssd/$USER/part_round.log; tail -n 2 /mnt/localssd/$USER/part_lane_*.log; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader'
