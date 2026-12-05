#!/usr/bin/env bash
# Hidden prompts for the LLM keys (memory only), then the I1 intent judge on ALL validation speech clips for
# x0.65 and the 6 per-part runs (one run at a time, 18 requests per key). Cached per clip: safe to re-run.
#   ssh -t interiit "srun --jobid=7238 --overlap --pty bash -c 'setsid bash ~/sarvam_v7/lora_finetuning/cluster/judge_parts.sh'"  (keys typed at hidden prompts)
cd "$HOME/sarvam_v7/lora_finetuning"
K=""
for i in 1 2 3 4; do
  read -r -s -p "LLM API key $i (Enter = no more keys): " k; echo
  [ -z "$k" ] && break
  K="${K:+$K,}$k"
done
[ -z "$K" ] && { echo "no keys entered"; exit 1; }
export LLM_API_KEYS="$K"; unset K k
S=/mnt/localssd/$USER/fast_suite
todo="${TODO:-pt_text040 pt_dep040 pt_top040 pt_text100 pt_dep100 pt_seed2 x065_ta060 x065_ta070}"
for i in $(seq 1 240); do                       # waits up to 4 h; judges each run as soon as it is generated
  [ -z "$todo" ] && break
  r=""; for c in $todo; do
    if [ $c = sweep_x065 ] || grep -q "FAST SUITE GEN DONE" $S/$c.gen.log 2>/dev/null; then r=$c; break; fi
  done
  [ -z "$r" ] && { echo "[$(date +%T)] waiting for generation: $todo"; sleep 60; continue; }
  todo=$(echo $todo | tr ' ' '\n' | grep -v -x $r | tr '\n' ' ')
  echo "=== judging $r"
  ~/venvs/sarvam-lora/bin/python cluster/judge_intent_sweep.py 5000 $r 2>&1 | tail -n 4 | tee -a $S/part_round_judge.txt
done
unset LLM_API_KEYS
echo "=== INTENT JUDGE DONE"
