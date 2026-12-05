#!/usr/bin/env bash
# Hidden prompts for the LLM keys (memory only), then the I1 judge on 500 validation clips for the given runs.
#   srun --jobid=6976 --overlap --pty bash cluster/judge_intent_sweep.sh sweep_base sweep_x100 sweep_x085 ...
cd "$HOME/sarvam_v7/lora_finetuning"
K=""
for i in 1 2 3 4; do
  read -r -s -p "LLM API key $i (Enter = no more keys): " k; echo
  [ -z "$k" ] && break
  K="${K:+$K,}$k"
done
export LLM_API_KEYS="$K"
PY=~/venvs/gate0/bin/python
$PY -c 'import openai' 2>/dev/null || PY=~/venvs/sarvam-lora/bin/python
$PY cluster/judge_intent_sweep.py 500 "$@" 2>&1 | tee -a /mnt/localssd/$USER/judge_sweep.log
unset LLM_API_KEYS K k
