#!/usr/bin/env bash
# Interactive mode (run this inside tmux): gets a GPU with srun and runs the pipeline in the foreground.
# run_eval.py asks for the HF token and LLM key on this terminal.
#   ./run_interactive.sh --model-repo <org>/<checkpoint-repo> --run-name baseline
# Add --partition=... etc. through SRUN_OPTS, e.g.  SRUN_OPTS="--partition=gpu" ./run_interactive.sh ...
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
LOG="logs/interactive_$(date +%Y%m%d_%H%M%S).out"
echo "log: $LOG"
srun --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=04:00:00 ${SRUN_OPTS:-} --pty \
  bash -c 'source ./env.sh; nvidia-smi --query-gpu=name,memory.total --format=csv; python run_eval.py "$@"' _ "$@" \
  2>&1 | tee "$LOG"
