#!/usr/bin/env bash
# Quick test (fast suite: 200 val speech clips + 40 noise-only) on v9 checkpoints to pick the best one.
# Same suite, decoding and scoring as the trials; base (v9_base.jsonl) and the Tight trial scored alongside.
# Log: $SSD/v9_qt.log.  Run detached: setsid nohup srun --jobid=6418 --overlap bash cluster/run_quicktests_v9.sh &
set -uo pipefail
SSD="/mnt/localssd/$USER"
exec >> "$SSD/v9_qt.log" 2>&1
cd "$HOME/sarvam_v7/lora_finetuning"
export PATH="$HOME/.local/bin:$PATH"
source ./setup.sh activate >/dev/null 2>&1
export TMPDIR="$SSD/tmp" UV_CACHE_DIR="$SSD/uv" PYTHONPYCACHEPREFIX="$SSD/pycache" HF_HOME="$SSD/hf" WANDB_MODE=offline
C=configs/variants/v9_full.yaml
R="$SSD/lora_runs/sarvam_v7/v9_full/checkpoints"
S="$SSD/fast_suite"
STEPS="${STEPS:-2100 1800 1500 1200 900 600 300}"
echo "[$(date +%T)] === quick tests start: $STEPS"
# leakage guard: no suite clip may be in the v9 training manifest
python3 - <<'PY' || { echo "=== LEAK CHECK FAILED: suite clips in v9 train"; exit 1; }
import json, os, sys
suite = os.path.expandvars("/mnt/localssd/$USER/fast_suite/suite_v1.jsonl")
ids = {json.loads(l).get("id") for l in open(suite)} - {None}
train = {json.loads(l)["id"] for l in open(os.path.expanduser("~/sarvam_v7_data/v9/final/train.jsonl"))}
print(f"suite speech clips {len(ids)}, in v9 train: {len(ids & train)}")
sys.exit(1 if ids & train else 0)
PY
outs=()
for st in $STEPS; do
  ck="$R/step_$(printf %08d "$st")"
  out="$S/v9full_s$st.jsonl"
  echo "[$(date +%T)] --- step $st: export"
  folder=$(uv run --no-sync --env-file .env.run python cluster/export_for_suite.py "$C" "$ck" 2>"$S/v9full_s$st.export.log" | tail -n 1)
  [ -d "$folder" ] || { echo "=== EXPORT FAILED step $st"; tail -n 20 "$S/v9full_s$st.export.log"; continue; }
  echo "[$(date +%T)] --- step $st: generate"
  bash cluster/fs_run.sh gen "$folder" "$out" > "$S/v9full_s$st.gen.log" 2>&1 || { echo "=== GEN FAILED step $st"; tail -n 20 "$S/v9full_s$st.gen.log"; continue; }
  echo "[$(date +%T)] --- step $st: done"
  outs+=("$out")
done
echo "[$(date +%T)] === scoring ${#outs[@]} checkpoints + base + tight trial"
bash cluster/fs_run.sh score "$S/v9_base.jsonl" "$S/v9_tight.jsonl" "${outs[@]}" --metricx \
  --out "$S/v9full_qt_score.json" > "$S/v9full_qt_score.txt" 2>&1 || echo "=== SCORE FAILED"
bash cluster/fs_run.sh qe "$S/v9_base.jsonl" "$S/v9_tight.jsonl" "${outs[@]}" > "$S/v9full_qt_qe.txt" 2>&1 || echo "=== QE FAILED"
cp "$S/v9full_qt_score.txt" "$S/v9full_qt_score.json" "$S/v9full_qt_qe.txt" "$HOME/sarvam_v7_data/v9/" 2>/dev/null
echo "[$(date +%T)] === QUICK TESTS DONE"
