#!/usr/bin/env bash
# Official full evaluation of dep040 at audio temp 0.6 (TAG dep040ta060), same procedure as v9's fair run:
# whole test set (1,998, test-ID sha 2910825e), 6 staggered streaming shards, calibrated rebuild (0.0248 s),
# then full scoring. It first WAITS for the scale-curve lanes (E/F) and their scorer to finish, then also runs
# the intent judge for the curve points with the same keys, then starts the shards.
# Run on the LOGIN node:  bash ~/sarvam_v7/lora_finetuning/cluster/eval_scaled.sh [TAG]   (TAG default 065)
# Secrets: hidden prompts -> process environment only (never written). Nothing is uploaded.
# Log: /mnt/localssd/$USER/eval_x<TAG>.log (visible on the GPU node)
set -euo pipefail
TAG="${1:-dep040ta060}"
PROJ="$HOME/sarvam_v7/lora_finetuning"
JOB=7238
read -r -s -p "1/6 team2-2-59 token (evaluation dataset): " HF_TOKEN; echo
read -r -s -p "2/6 IndicTrans2 gated-model token (Enter = same as 1): " HF_TOKEN_IT; echo
read -r -s -p "3/6 LLM API key 1: " K1; echo
read -r -s -p "4/6 LLM API key 2 (Enter = skip): " K2; echo
read -r -s -p "5/6 LLM API key 3 (Enter = skip): " K3; echo
read -r -s -p "6/6 LLM API key 4 (Enter = skip): " K4; echo
[ -n "$HF_TOKEN_IT" ] || HF_TOKEN_IT="$HF_TOKEN"
KEYS="$K1"; for k in "$K2" "$K3" "$K4"; do [ -n "$k" ] && KEYS="$KEYS,$k"; done
NKEYS=$(echo "$KEYS" | tr ',' '\n' | grep -c .)
LLM_API_KEY="$K1"; LLM_API_KEYS="$KEYS"
export HF_TOKEN HF_TOKEN_IT LLM_API_KEY LLM_API_KEYS
export LLM_PER_KEY_CAP=18 LLM_CONCURRENCY=$((18 * NKEYS)) LLM_MAX_TOKENS=16000 SCALE_TAG="$TAG"
echo "LLM keys: $NKEYS -> $LLM_CONCURRENCY parallel judge requests (18 per key)"
setsid nohup srun --jobid="$JOB" --overlap bash "$PROJ/cluster/eval_combo_run.sh" > /dev/null 2>&1 < /dev/null &
unset HF_TOKEN HF_TOKEN_IT LLM_API_KEY LLM_API_KEYS K1 K2 K3 K4 KEYS
sleep 75
srun --jobid="$JOB" --overlap tail -n 8 "/mnt/localssd/$USER/eval_x$TAG.log"
echo "If it says 'all secrets checked' above, it's running in the background: safe to close this window."
