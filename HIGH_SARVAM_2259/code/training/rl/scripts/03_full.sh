#!/usr/bin/env bash
# Ship 3: probe -> v9_best dev references -> LR sweep (3e-6, 1e-5; 25 updates each, same start and clip order)
# -> sweep pick -> main run (the winner continues; dev eval every 50 updates) until DEADLINE_MAIN.
# Resumable: re-run the same command; finished stages are skipped, the main run resumes from its checkpoint.
# Ends with == SUMMARY ==.
#   cd ~/rl_job && bash scripts/03_full.sh
set -euo pipefail
. "$(dirname "$0")/env.sh"
start_log full
RUNS="$RL_SCRATCH/runs"
in_roots "$RUNS" "$RL_SCRATCH/dev" "$RL_SCRATCH/probe" "$RL_ROOT/configs" "$RL_ROOT/logs"
mkdir -p "$RL_SCRATCH/runs"
fail() { mark FAIL "$1" "$2"; print_summary; exit 1; }
grep -q '"pass": true' "$RL_ROOT/tests/P2.json" 2>/dev/null || fail gate "P2 has not passed (scripts/02_smoke.sh)"
grep -q '"pass": true' "$RL_ROOT/tests/P3.json" 2>/dev/null || fail gate "P3 has not passed (scripts/02_smoke.sh)"
repo_guard
used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
[ "${used:-0}" -le 8000 ] || fail gpu "another process holds ${used} MiB on the shared GPU: not starting"

upload_bg() { "$PY" -c 'import sys; from rl.hub import upload_background as u; u(sys.argv[1], sys.argv[2], sys.argv[3])' "$@"; }
dev_line() {  # dev_line NAME -> one-line summary of the latest rl_dev.jsonl row with that name
  "$PY" - "$1" <<'PY'
import json, sys
from rl.select import latest
r = latest(sys.argv[1])
if not r:
    print("missing"); raise SystemExit
f = lambda k, n=3: "-" if r.get(k) is None else (f"{r[k]:.{n}f}" if isinstance(r[k], float) else str(r[k]))
print(f"chrF {f('chrf', 2)} l3 {f('l3_s')} first {f('first_word_s')} end {f('end_offset_s')} audio_end {f('audio_end_offset_s')} "
      f"flips {f('flip_rate')} ent {f('entity_recall')} utmos {f('utmos')} noise_words {f('noise_only_with_words')} "
      f"len {f('len_ratio')} abort {r.get('dev_abort')}")
PY
}

# 1. probe (no training): decisions written by its own rules
if [ ! -f "$RL_ROOT/configs/probe_decisions.json" ]; then
  deadline_ok "$DEADLINE_PROBE" || mark INFO deadline "DEADLINE_PROBE $DEADLINE_PROBE passed; probing anyway (needed for training)"
  say "probe (200 clips x 8 + greedy), log logs/probe.log"
  set +e; "$PY" -m rl.probe > "$RL_ROOT/logs/probe.log" 2>&1; rc=$?; set -e
  [ -f "$RL_ROOT/configs/probe_decisions.json" ] || { tail -n 30 "$RL_ROOT/logs/probe.log"; fail probe "crashed (rc $rc, logs/probe.log)"; }
fi
PROBE="$("$PY" -c 'import json; d=json.load(open("configs/probe_decisions.json")); print(("PASS" if d["go"] else "FAIL") + "|go=%s G=%s temp_text=%s beta_r1=%s q_thres=%.3f weights=%s explore=%s" % (d["go"], d["G"], d["temp_text"], d["beta_r1"], d["q_thres"], d["weights"], d["evidence"]["exploration"]))')"
mark "${PROBE%%|*}" probe "${PROBE#*|}"
upload_bg "$RL_ROOT/configs/probe_decisions.json" configs/probe_decisions.json "probe decisions"
if [ "${PROBE%%|*}" != PASS ]; then
  mark FAIL go "probe: no feasible weight set beats greedy, so RL has nothing to learn at these settings (SPEC 8); submit v9_best"
  print_summary; exit 2
fi

# 2. v9_best references on the val suite, at its deployment settings (no probe temp_text change)
for spec in "v9_best:--no-probe-temp" "v9_best_mini:--no-probe-temp --n-speech 100 --no-utmos"; do
  name="${spec%%:*}"; extra="${spec#*:}"
  if [ "$(dev_line "$name")" = missing ]; then
    say "dev eval $name"
    # shellcheck disable=SC2086
    "$PY" -m rl.dev_eval --name "$name" $extra > "$RL_ROOT/logs/dev_$name.log" 2>&1 || fail "dev_$name" "see logs/dev_$name.log"
  fi
  mark INFO "dev_$name" "$(dev_line "$name")"
done

# 3. LR sweep: 25 updates each, same seed / clip order / start; mini dev eval at update 25
for lr in 3e-6 1e-5; do
  run="lr$lr"
  if ! grep -q '"status": "done"' "$RUNS/$run/train_result.json" 2>/dev/null; then
    deadline_ok "$DEADLINE_SWEEP" || mark INFO deadline "DEADLINE_SWEEP passed during $run"
    say "sweep $run (25 updates), log logs/train_$run.log"
    set +e
    "$PY" -m rl.train --run "$run" --lr "$lr" --updates 25 --resume --deadline "$DEADLINE_MAIN" > "$RL_ROOT/logs/train_$run.log" 2>&1
    set -e
  fi
  st="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["status"], d["update"], d["median_update_s"])' "$RUNS/$run/train_result.json" 2>/dev/null || echo "crashed")"
  mark INFO "sweep_$run" "$st"
  if [ -f "$RUNS/$run/ckpt_00025/adapter.safetensors" ] && [ "$(dev_line "${run}_u00025_mini")" = missing ]; then
    "$PY" -m rl.dev_eval --name "${run}_u00025_mini" --adapter "$RUNS/$run/ckpt_00025/adapter.safetensors" \
      --n-speech 100 --no-utmos --run "$run" --update 25 --ref v9_best_mini > "$RL_ROOT/logs/dev_${run}_mini.log" 2>&1 || true
  fi
  mark INFO "dev_${run}_u25" "$(dev_line "${run}_u00025_mini")"
done
"$PY" -m rl.select sweep --runs lr3e-6,lr1e-5 --ref v9_best_mini --update 25 > "$RL_ROOT/logs/sweep_pick.log" 2>&1 || fail sweep_pick "see logs/sweep_pick.log"
PICK="$(python3 -c 'import json; p=json.load(open("configs/sweep_pick.json"))["pick"]; print(p.get("run") or "new", p.get("lr", ""), p["rule"], "FLAGGED" if p.get("flagged") else "")')"
mark INFO sweep_pick "$PICK"

# 4. main run: the winner continues (no restart) until DEADLINE_MAIN; dev eval every 50 updates
read -r MAIN LR_MAIN <<<"$(python3 -c '
import json
p = json.load(open("configs/sweep_pick.json"))["pick"]
print(p["run"], p["run"][2:]) if p.get("run") else print("lr1e-6", "1e-6")')"
if ! deadline_ok "$DEADLINE_MAIN"; then
  mark INFO main "DEADLINE_MAIN passed: no main training"
else
  say "main run $MAIN (lr $LR_MAIN) until $DEADLINE_MAIN, log logs/train_main.log"
  set +e
  "$PY" -m rl.train --run "$MAIN" --lr "$LR_MAIN" --updates 100000 --resume --deadline "$DEADLINE_MAIN" \
    --dev-every 50 --dev-ref v9_best >> "$RL_ROOT/logs/train_main.log" 2>&1
  rc=$?
  set -e
  mark INFO main "$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d)' "$RUNS/$MAIN/train_result.json" 2>/dev/null || echo "rc $rc, no result (logs/train_main.log)")"
fi
echo "$MAIN" > "$RL_ROOT/configs/main_run.txt"

# 5. checkpoint ranking on the val suite (selection rule + audio-timing agreement)
"$PY" -m rl.select final --ref v9_best --stage checkpoints > "$RL_ROOT/logs/select_checkpoints.log" 2>&1 || true
mark INFO select_checkpoints "$(tail -n 13 "$RL_ROOT/logs/select_checkpoints.log" | head -n 1)"
"$PY" -m rl.report status "Ship 3 main run" "main $MAIN"
for f in rl_train_lr3e-6.jsonl rl_train_lr1e-5.jsonl "rl_train_$MAIN.jsonl" rl_dev.jsonl; do
  [ -f "$RL_ROOT/logs/$f" ] && upload_bg "$RL_ROOT/logs/$f" "logs/$f" "train logs"
done
upload_bg "$RL_ROOT/configs" configs "configs after main run"
mark INFO next "bash scripts/04_final_weights.sh (selection variants + export)"
print_summary
