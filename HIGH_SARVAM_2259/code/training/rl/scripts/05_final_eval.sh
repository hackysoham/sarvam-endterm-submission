#!/usr/bin/env bash
# Official test evaluation of the RL pick (RL_FINAL_EVAL): private-repo check -> pipeline smoke (first test clip of
# each shard: v9_best must reproduce its official text; RL pick must run) -> 6-shard Stage A on all 1,998 clips ->
# merge -> calibrated rebuild (0.0248 s) -> run_eval scoring -> eval/test/ -> compare_final.py -> upload.
# The test set is used ONCE, here. Resumable (finished shards are kept). Ends with == SUMMARY ==.
# Needs in ~/.rl_secrets (typed by the user on the cluster): HF_TOKEN_IT (IndicTrans2 access) and LLM_API_KEYS.
#   cd ~/rl_job && bash scripts/05_final_eval.sh
set -euo pipefail
. "$(dirname "$0")/env.sh"
start_log final_eval
in_roots "$RL_SCRATCH/final" "$RL_ROOT/eval" "$RL_ROOT/logs"
fail() { mark FAIL "$1" "$2"; print_summary; exit 1; }
repo_guard
[ -f "$RL_ROOT/configs/final_weights.json" ] || fail weights "run scripts/04_final_weights.sh first"
grep -q '"verified": true' "$RL_ROOT/configs/final_weights.json" || fail weights "exported weights not verified"
deadline_ok "$DEADLINE_FINAL_EVAL_START" || mark INFO deadline "started after DEADLINE_FINAL_EVAL_START (user: RL first, then the eval)"
for v in HF_TOKEN_MAIN HF_TOKEN_IT LLM_API_KEYS; do
  [ -n "${!v:-}" ] || fail secrets "$v missing in ~/.rl_secrets (add it on the cluster; never in chat)"
done
mark PASS secrets "HF_TOKEN_MAIN, HF_TOKEN_IT, LLM_API_KEYS present (values not shown)"

EVAL_HOME="$HOME/sarvam_v7/lora_finetuning"
run_driver() {  # official env: team caches (HF models already downloaded), secrets passed by name only
  ( cd "$EVAL_HOME" || exit 1
    export PATH="$HOME/.local/bin:$PATH"
    unset HF_HOME TORCH_HOME XDG_CACHE_HOME
    export HF_TOKEN="$HF_TOKEN_MAIN" HF_TOKEN_IT LLM_API_KEYS TMPDIR="$RL_SCRATCH/tmp"
    # shellcheck disable=SC1091
    source ./setup.sh activate
    uv run --no-sync --env-file .env.run python "$RL_ROOT/rl/final_eval_driver.py" "$1" )
}

if ! grep -q '^PASS: smoke_v9_best' "$RL_ROOT/logs/final_smoke.log" 2>/dev/null || ! grep -q '^PASS: smoke_rl_pick' "$RL_ROOT/logs/final_smoke.log"; then
  set +e; run_driver smoke > "$RL_ROOT/logs/final_smoke.log" 2>&1; set -e
fi
for t in smoke_v9_best smoke_rl_pick; do
  line="$(grep -E "^(PASS|FAIL): $t" "$RL_ROOT/logs/final_smoke.log" | tail -n 1 || true)"
  [ -n "$line" ] && mark "${line%%:*}" "$t" "${line#*| }" || mark FAIL "$t" "not reached: $(tail -n 2 "$RL_ROOT/logs/final_smoke.log" | tr '\n' ' ' | cut -c1-200)"
done
grep -q '^PASS: smoke_v9_best' "$RL_ROOT/logs/final_smoke.log" && grep -q '^PASS: smoke_rl_pick' "$RL_ROOT/logs/final_smoke.log" \
  || { print_summary; exit 1; }

if [ ! -f "$RL_ROOT/eval/test/consolidated_results.json" ]; then
  say "official eval of the RL pick (6 shards, ~3.5 h Stage A + ~2.5 h scoring), log logs/final_eval_driver.log"
  set +e; run_driver full >> "$RL_ROOT/logs/final_eval_driver.log" 2>&1; rc=$?; set -e
  [ "$rc" -eq 0 ] || { tail -n 20 "$RL_ROOT/logs/final_eval_driver.log"; fail final_eval "rc $rc (re-run resumes finished shards)"; }
fi
mark PASS final_eval "eval/test/consolidated_results.json"
"$PY" -m rl.compare_final --rl "$RL_ROOT/eval/test/per_record_results.jsonl" > "$RL_ROOT/logs/compare_final.log" 2>&1 || fail compare "see logs/compare_final.log"
mark PASS compare "$(grep -m1 -E 'RL vs v9_best|summary' "$RL_ROOT/logs/compare_final.log" | cut -c1-200)"
"$PY" -c 'from rl.hub import upload_background as u; u("eval", "eval", "final test evaluation"); u("README.md", "README.md", "final table")'
print_summary
