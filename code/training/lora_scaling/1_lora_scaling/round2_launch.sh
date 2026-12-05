#!/usr/bin/env bash
# Round 2 of the LoRA-scale sweep: x0.65 (lane C) and x0.75 (lane D) in parallel, then re-score all 8 runs.
cd ~/sarvam_v7/lora_finetuning
setsid nohup srun --jobid=6976 --overlap bash cluster/run_scale_lane.sh C 0.65 > /dev/null 2>&1 &
setsid nohup srun --jobid=6976 --overlap bash cluster/run_scale_lane.sh D 0.75 > /dev/null 2>&1 &
setsid nohup srun --jobid=6976 --overlap bash cluster/score_scale_sweep.sh \
  "sweep_base sweep_x100 sweep_x085 sweep_x075 sweep_x070 sweep_x065 sweep_x055 sweep_x040" > /dev/null 2>&1 &
sleep 5
echo launched
