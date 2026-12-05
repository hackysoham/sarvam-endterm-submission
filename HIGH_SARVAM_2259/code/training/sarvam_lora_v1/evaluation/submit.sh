#!/usr/bin/env bash
# Batch mode: asks for the secrets here (nothing is echoed), then submits job.slurm.
#   ./submit.sh --model-repo <org>/<checkpoint-repo> --run-name baseline [more run_eval.py options]
# The secrets go to a file only you can read, which the job deletes when it ends.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

read -rsp "Hugging Face token (dataset + model repos): " HF_TOKEN; echo
read -rsp "LLM API key: " LLM_API_KEY; echo
read -rsp "Separate HF token for the MODEL repo (Enter = same): " HF_TOKEN_MODEL; echo

umask 077
SECRETS="$HOME/.s2st_secrets_$(date +%s)_$RANDOM"
{
  echo "HF_TOKEN=$HF_TOKEN"
  echo "LLM_API_KEY=$LLM_API_KEY"
  [ -n "$HF_TOKEN_MODEL" ] && echo "HF_TOKEN_MODEL=$HF_TOKEN_MODEL"
} > "$SECRETS"
unset HF_TOKEN LLM_API_KEY HF_TOKEN_MODEL

sbatch --export=ALL,S2ST_SECRETS="$SECRETS" job.slurm "$@"
echo "Follow the log with:  tail -f logs/s2st_eval_<jobid>.out"
