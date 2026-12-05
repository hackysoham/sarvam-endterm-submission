#!/usr/bin/env bash
# Ship 2 gate on the GPU node (SPEC 7): reward/advantage/loss unit tests (P4 + L1-L3) and the GPU smoke:
# lora_reach, P2 log-prob parity, P3 zero update, P5 timing. Nothing is trained (LR = 0).
# Ends with == SUMMARY ==.
#   cd ~/rl_job && bash scripts/02_smoke.sh
set -euo pipefail
. "$(dirname "$0")/env.sh"
start_log smoke
SMOKE_DIR="$RL_SCRATCH/runs/smoke"
in_roots "$SMOKE_DIR" "$RL_ROOT/tests" "$RL_ROOT/logs"
fail() { mark FAIL "$1" "$2"; print_summary; exit 1; }
if ! deadline_ok "$DEADLINE_SMOKE"; then mark INFO deadline "DEADLINE_SMOKE $DEADLINE_SMOKE has passed (running anyway: gate only)"; fi
[ -f "$RL_ROOT/configs/venv.txt" ] || fail setup "run scripts/setup_env.sh first"
[ -f "$RL_ROOT/data/rl_clips.jsonl" ] || fail prep "data/rl_clips.jsonl missing: run scripts/01_prep.sh"
[ -f "$RL_SCRATCH/models/v9_best/start_weights.json" ] || fail prep "v9_best model folder missing: run scripts/01_prep.sh"
grep -q '"pass": true' "$RL_ROOT/tests/P1.json" 2>/dev/null || fail prep "P1 did not pass"
repo_guard

# 1. GPU must be free enough (shared team allocation)
used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
mark INFO gpu "$(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | head -n 1)"
if [ "${used:-0}" -gt 8000 ]; then
  fail gpu "another process already holds ${used} MiB on the GPU (shared allocation): not starting; ask the team"
fi

# 2. CPU unit tests: P4 reward cases + L2 advantages/credit + L3 loss + LoRA policy on a tiny LM
if "$PY" -m pytest -q -p no:cacheprovider tests/test_rewards_p4.py > "$RL_ROOT/logs/smoke_p4.txt" 2>&1; then
  mark PASS P4 "$(tail -n 1 "$RL_ROOT/logs/smoke_p4.txt")"
else
  mark FAIL P4 "$(tail -n 1 "$RL_ROOT/logs/smoke_p4.txt") (logs/smoke_p4.txt)"
fi
if NO_TORCH_COMPILE=1 "$PY" -m pytest -q -p no:cacheprovider tests > "$RL_ROOT/logs/smoke_pytest.txt" 2>&1; then
  mark PASS unit_tests "$(tail -n 1 "$RL_ROOT/logs/smoke_pytest.txt")"
else
  mark FAIL unit_tests "$(tail -n 1 "$RL_ROOT/logs/smoke_pytest.txt") (logs/smoke_pytest.txt)"
fi

# 3. GPU smoke (one process, one model load)
say "GPU smoke: lora_reach, P2, P3, P5 (log logs/smoke_gpu.log)"
set +e
"$PY" -m rl.smoke --out-dir "$RL_ROOT/tests" > "$RL_ROOT/logs/smoke_gpu.log" 2>&1
rc=$?
set -e
for t in lora_reach P2 P3 P5; do
  line="$(grep -E "^(PASS|FAIL): $t \|" "$RL_ROOT/logs/smoke_gpu.log" | tail -n 1 || true)"
  if [ -n "$line" ]; then
    mark "${line%%:*}" "$t" "${line#*| }"
  else
    mark FAIL "$t" "not reached (rc $rc): $(grep -E 'Error|error|Traceback' "$RL_ROOT/logs/smoke_gpu.log" | tail -n 1 | cut -c1-240)"
  fi
done
[ "$rc" -eq 0 ] || tail -n 30 "$RL_ROOT/logs/smoke_gpu.log"

# 4. uploads (background, token-scanned): test results + logs only, never rollout dumps
"$PY" -m rl.report status "Ship 2 smoke" "rc $rc"
"$PY" - <<'PY'
import os
from pathlib import Path
from rl.hub import upload_background
R = Path(os.environ["RL_ROOT"])
for local, remote in [(R / "STATUS.md", "STATUS.md"), (R / "tests", "tests"), (R / "logs", "logs/smoke")]:
    upload_background(local, remote, f"smoke: {remote}")
PY
mark INFO uploads "queued: STATUS, tests, logs (logs/upload.log)"
print_summary
