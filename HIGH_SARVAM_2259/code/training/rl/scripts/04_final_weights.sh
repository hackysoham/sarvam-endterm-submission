#!/usr/bin/env bash
# Selection (SPEC 11) on the val suite, then export of the RL pick for the official pipeline.
#   1. best checkpoint of the main run (selection rule + audio/text timing agreement)
#   2. variants: RL LoRA scale s in {0.5, 0.75, 1.0} at the training temp_text, then temp_text +-0.1 at the best s
#   3. pick among the variants (same rule); none feasible -> submit v9_best (no export)
#   4. merged weights + LM_GEN_OVERRIDE for prepare_model_folder; sha256 + settings in configs/final_weights.json
# Resumable. Ends with == SUMMARY ==.
#   cd ~/rl_job && bash scripts/04_final_weights.sh
set -euo pipefail
. "$(dirname "$0")/env.sh"
start_log final_weights
in_roots "$RL_SCRATCH/final" "$RL_SCRATCH/dev" "$RL_ROOT/configs" "$RL_ROOT/logs"
fail() { mark FAIL "$1" "$2"; print_summary; exit 1; }
repo_guard
MAIN="$(cat "$RL_ROOT/configs/main_run.txt" 2>/dev/null || true)"
[ -n "$MAIN" ] || fail main "configs/main_run.txt missing: run scripts/03_full.sh first"

"$PY" -m rl.select final --ref v9_best --stage checkpoints > "$RL_ROOT/logs/select_checkpoints.log" 2>&1 || fail select "see logs/select_checkpoints.log"
read -r CK TT <<<"$("$PY" -c '
import json
d = json.load(open("configs/selection_checkpoints.json"))
p = d["pick"]
print(p["ckpt"], p["temp_text"]) if p else print("none", "none")')"
if [ "$CK" = none ]; then
  mark FAIL rl_pick "no feasible RL checkpoint on the val suite: submit v9_best (SPEC 11); see logs/select_checkpoints.log"
  print_summary; exit 2
fi
ADP="$RL_SCRATCH/runs/$MAIN/$CK/adapter.safetensors"
[ -f "$ADP" ] || fail rl_pick "$ADP missing"
mark PASS best_checkpoint "$MAIN/$CK (temp_text $TT)"

dev() {  # dev NAME SCALE TEMP
  if ! grep -q "\"name\": \"$1\"" "$RL_ROOT/logs/rl_dev.jsonl" 2>/dev/null; then
    "$PY" -m rl.dev_eval --name "$1" --adapter "$ADP" --scale "$2" --temp-text "$3" --run "$MAIN" --ref v9_best \
      > "$RL_ROOT/logs/dev_$1.log" 2>&1 || fail "dev_$1" "see logs/dev_$1.log"
  fi
}
for s in 0.5 0.75 1.0; do dev "sel_s${s}_t${TT}" "$s" "$TT"; done
BEST_S="$("$PY" -c '
import json, sys
from rl.select import rank, latest, dev_rows
ref = latest("v9_best")
c = [latest(f"sel_s{s}_t{sys.argv[1]}") for s in ("0.5", "0.75", "1.0")]
r = rank([x for x in c if x], ref)
print(r[0]["scale"] if r and r[0]["feasible"] else 1.0)' "$TT")"
for dt in -0.1 0.1; do
  t="$(python3 -c "print(round($TT + $dt, 3))")"
  dev "sel_s${BEST_S}_t${t}" "$BEST_S" "$t"
done
"$PY" -m rl.select final --ref v9_best --stage variants > "$RL_ROOT/logs/select_variants.log" 2>&1 || fail select "see logs/select_variants.log"
read -r S T <<<"$("$PY" -c '
import json
p = json.load(open("configs/selection.json"))["pick"]
print(p["scale"], p["temp_text"]) if p else print("none", "none")')"
if [ "$S" = none ]; then
  mark FAIL rl_pick "no feasible variant: submit v9_best (SPEC 11); see logs/select_variants.log"
  print_summary; exit 2
fi
mark PASS rl_pick "$MAIN/$CK scale $S temp_text $T ($(grep -m1 'SELECT' "$RL_ROOT/logs/select_variants.log" | cut -c1-160))"

if [ ! -f "$RL_ROOT/configs/final_weights.json" ] || ! grep -q "\"adapter\": \"$ADP\"" "$RL_ROOT/configs/final_weights.json" \
   || ! grep -q "\"scale\": $S" "$RL_ROOT/configs/final_weights.json"; then
  "$PY" -m rl.final_weights --adapter "$ADP" --scale "$S" --temp-text "$T" --name rl_pick > "$RL_ROOT/logs/final_weights.log" 2>&1 \
    || { tail -n 20 "$RL_ROOT/logs/final_weights.log"; fail final_weights "see logs/final_weights.log"; }
fi
line="$(grep -E '^(PASS|FAIL): final_weights' "$RL_ROOT/logs/final_weights.log" | tail -n 1)"
mark "${line%%:*}" final_weights "${line#*| }"
"$PY" -c 'import sys; from rl.hub import upload_background as u; [u(f"configs/{f}", f"configs/{f}", "selection") for f in ("selection.json", "selection_checkpoints.json", "final_weights.json", "final_weights.sha256")]'
mark INFO next "bash scripts/05_final_eval.sh"
print_summary
