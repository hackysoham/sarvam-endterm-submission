#!/usr/bin/env bash
# Round 3 (distribution curve): x0.50 + x0.80 (lane E), x0.60 + x0.90 (lane F), then re-score all 12 runs.
cd ~/sarvam_v7/lora_finetuning
setsid nohup srun --jobid=6976 --overlap bash cluster/run_scale_lane.sh E 0.50 0.80 > /dev/null 2>&1 &
setsid nohup srun --jobid=6976 --overlap bash cluster/run_scale_lane.sh F 0.60 0.90 > /dev/null 2>&1 &
setsid nohup srun --jobid=6976 --overlap bash cluster/score_scale_sweep.sh \
  "sweep_base sweep_x100 sweep_x090 sweep_x085 sweep_x080 sweep_x075 sweep_x070 sweep_x065 sweep_x060 sweep_x055 sweep_x050 sweep_x040" > /dev/null 2>&1 &
sleep 60
tail -n 3 /mnt/localssd/$USER/scale_lane_E.log /mnt/localssd/$USER/scale_lane_F.log /mnt/localssd/$USER/scale_score.log
