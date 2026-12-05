#!/usr/bin/env bash
# Run the evaluation directly on the shared GPU node (no srun / sbatch: the
# cluster now forbids new jobs). Use it from `ssh interiit-gpu`, inside tmux.
#   ./run_on_gpu_node.sh --model-repo <model folder> --run-name baseline [more run_eval.py options]
# run_eval.py reads HF_TOKEN / LLM_API_KEY from the environment, otherwise asks
# for them on this terminal (hidden). Nothing secret is written to the log.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
LOG="logs/eval_$(date +%Y%m%d_%H%M%S).out"
echo "log: $LOG"
source ./env.sh
{
  echo "host $(hostname)  start $(date)"
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
  python run_eval.py "$@"
  echo "end $(date)"
} 2>&1 | tee "$LOG"
