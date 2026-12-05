#!/usr/bin/env bash
# One lane of the LoRA-scale sweep. Items: "base" or a scale like 0.55 (1.0 = v9 itself, same code path).
# Per item: scaled adapter -> merged model folder -> quick-test generation on suite_val_full.jsonl.
#   setsid nohup srun --jobid=6976 --overlap bash cluster/run_scale_lane.sh A base 0.40 0.70 > /dev/null 2>&1 &
# Log: $SSD/scale_lane_<A|B>.log
set -uo pipefail
LANE="$1"; shift
SSD="/mnt/localssd/$USER"
exec >> "$SSD/scale_lane_$LANE.log" 2>&1
cd "$HOME/sarvam_v7/lora_finetuning"
set -a; source .env.run; set +a
export PYTHONPATH="$PWD/src" HF_HOME="$SSD/eval_cache" HF_HUB_OFFLINE=1 TMPDIR="$SSD/tmp" PYTHONPYCACHEPREFIX="$SSD/pycache" \
  TORCH_HOME="$SSD/torch" TRITON_CACHE_DIR="$SSD/triton" FAST_SUITE_FILE="$SSD/fast_suite/suite_val_full.jsonl"
PY=~/venvs/sarvam-lora/bin/python
C=configs/variants/v9_eval.yaml
CK="$RUN_OUTPUT_DIR/v9_full/checkpoints"
S="$SSD/fast_suite"
for item in "$@"; do
  if [ "$item" = base ]; then name=sweep_base; choice=base
  else
    tag=$(printf "%03d" "$(python3 -c "print(round(float('$item')*100))")")
    name="sweep_x$tag"; choice="$CK/v9s1500_x$tag"
    for i in $(seq 1 240); do [ -f "$CK/step_00001500/adapter.safetensors" ] && break; sleep 15; done   # wait for the fetch
    [ -f "$CK/step_00001500/adapter.safetensors" ] || { echo "=== NO V9 ADAPTER after 60 min: $item skipped"; continue; }
    [ -f "$choice/adapter.safetensors" ] || $PY cluster/make_scaled_adapter.py "$CK/step_00001500" "$item" "$choice" || { echo "=== SCALE FAILED $item"; continue; }
  fi
  echo "[$(date +%T)] === $name: export"
  folder=$($PY cluster/export_for_suite.py "$C" "$choice" 2>>"$S/$name.export.log" | tail -n 1)
  [ -d "$folder" ] || { echo "=== EXPORT FAILED $name"; tail -n 8 "$S/$name.export.log"; continue; }
  echo "[$(date +%T)] === $name: generate ($folder)"
  $PY cluster/fast_suite.py gen "$folder" "$S/$name.jsonl" > "$S/$name.gen.log" 2>&1 \
    || { echo "=== GEN FAILED $name"; tail -n 8 "$S/$name.gen.log"; continue; }
  echo "[$(date +%T)] === $name DONE"
done
echo "[$(date +%T)] === LANE $LANE DONE"
