#!/usr/bin/env bash
# One lane of the per-part scaling round (validation only). Items: NAME:ARG,ARG  where ARG is part=scale
# (text_head / depformer / temporal_top; everything else at x0.65) or seed=N (x0.65 adapter, batch seeds + N).
# Per item: adapter -> merged model folder -> fast-suite generation on suite_val_full.jsonl, audio saved.
#   bash cluster/run_part_lane.sh A pt_text040:text_head=0.40 pt_text100:text_head=1.00
# Log: $SSD/part_lane_<A|B|C>.log
set -uo pipefail
LANE="$1"; shift
SSD="/mnt/localssd/$USER"
exec >> "$SSD/part_lane_$LANE.log" 2>&1
cd "$HOME/sarvam_v7/lora_finetuning"
set -a; source .env.run; set +a
export PYTHONPATH="$PWD/src" HF_HOME="$SSD/eval_cache" HF_HUB_OFFLINE=1 TMPDIR="$SSD/tmp" PYTHONPYCACHEPREFIX="$SSD/pycache" \
  TORCH_HOME="$SSD/torch" TRITON_CACHE_DIR="$SSD/triton" FAST_SUITE_FILE="$SSD/fast_suite/suite_val_full.jsonl"
PY=~/venvs/sarvam-lora/bin/python
C=configs/variants/v9_eval.yaml
CK="$RUN_OUTPUT_DIR/v9_full/checkpoints"
S="$SSD/fast_suite"
for item in "$@"; do
  name="${item%%:*}"; args="${item#*:}"
  seed=0; parts=()
  for a in ${args//,/ }; do
    case "$a" in seed=*) seed="${a#seed=}" ;; *) parts+=("$a") ;; esac
  done
  if [ ${#parts[@]} -eq 0 ]; then choice="$CK/v9s1500_x065"
  else
    choice="$CK/v9s1500_$name"
    [ -f "$choice/adapter.safetensors" ] || $PY cluster/make_scaled_adapter.py "$CK/step_00001500" 0.65 "$choice" "${parts[@]}" \
      || { echo "=== SCALE FAILED $name"; continue; }
  fi
  echo "[$(date +%T)] === $name: export ($choice)"
  folder=$($PY cluster/export_for_suite.py "$C" "$choice" 2>>"$S/$name.export.log" | tail -n 1)
  [ -d "$folder" ] || { echo "=== EXPORT FAILED $name"; tail -n 8 "$S/$name.export.log"; continue; }
  echo "[$(date +%T)] === $name: generate ($folder, seed offset $seed)"
  $PY cluster/fast_suite.py gen "$folder" "$S/$name.jsonl" --seed-offset "$seed" --save-audio "$S/audio_$name" > "$S/$name.gen.log" 2>&1 \
    || { echo "=== GEN FAILED $name"; tail -n 8 "$S/$name.gen.log"; continue; }
  echo "[$(date +%T)] === $name DONE"
done
echo "[$(date +%T)] === LANE $LANE DONE"
