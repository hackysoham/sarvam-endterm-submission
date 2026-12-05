#!/usr/bin/env bash
# v9 final dataset -> training-ready (does NOT train). Log: $SSD/v9_build.log. No token needed.
#   1 (separately, cluster/download_v9.sh: the download needs the token prompt) + count check
#   2 map punctuated text -> MFA word times (all rows)          3 Hindi<->English word links (GPU)
#   4 silence plans (POLICIES["v9"]) -> train/val manifests     5 entity tags (spaCy)
#   6 validate + prepare-tokens (Mimi token cache, clean + 2 noisy variants) (GPU)
#   7 back up the token cache + manifests to HOME (survives node changes)
# Run detached so a tunnel drop cannot kill it (srun is the long-lived parent):
#   setsid nohup srun --jobid=6418 --overlap bash cluster/run_build_v9.sh STAGE > /dev/null 2>&1 &
# STAGE: prep  = steps 2-5 (need only the manifests: can run while the audio downloads)
#        cache = steps 1, 6, 7 (need every WAV)          all = both (default)
set -euo pipefail
SSD="/mnt/localssd/$USER"
DATA="$SSD/datasets/v9_final"
WORK="$SSD/v9_build"
FINAL="$HOME/sarvam_v7_data/v9/final"
REV=f7c0f198b7f43b5c64d270d7dca50d2abd908d05
C=configs/variants/v9_full.yaml
STAGE="${1:-all}"
cd "$HOME/sarvam_v7/lora_finetuning"
exec >> "$SSD/v9_build.log" 2>&1
export PATH="$HOME/.local/bin:$PATH"
source ./setup.sh activate >/dev/null 2>&1
export TMPDIR="$SSD/tmp" XDG_CACHE_HOME="$SSD/xdg/cache" UV_CACHE_DIR="$SSD/uv" HF_HOME="$SSD/hf" \
  TORCH_HOME="$SSD/torch" TRITON_CACHE_DIR="$SSD/triton" PYTHONPYCACHEPREFIX="$SSD/pycache" \
  NUMBA_CACHE_DIR="$SSD/numba" CUDA_CACHE_PATH="$SSD/cuda" MPLCONFIGDIR="$SSD/mpl" WANDB_MODE=offline \
  WANDB_DIR="$SSD/wandb"
mkdir -p "$DATA" "$WORK" "$FINAL" "$SSD/tmp" "$SSD/entity_tags"
EV=evaluation/.venv/bin/python
py() { uv run --no-sync python "$@"; }
lora() { uv run --no-sync --env-file .env.run sarvam-lora "$@"; }

if [ "$STAGE" = prep ] || [ "$STAGE" = all ]; then
for s in train val; do [ -f "$DATA/splits/$s/manifest.jsonl" ] || { echo "=== no $s manifest yet"; exit 1; }; done
echo "=== 2 text->MFA mapping $(date +%T)"
py cluster/build_v9_final.py map "$DATA" "$WORK"

echo "=== 3 word links (GPU) $(date +%T)"
"$EV" cluster/build_align_map.py "$WORK/align_map.jsonl" --input "$WORK/align_input.jsonl" > "$WORK/align_map.log" 2>&1
tail -n 3 "$WORK/align_map.log"

echo "=== 4 silence plans $(date +%T)"
py cluster/build_v9_final.py plans "$DATA" "$WORK" "$REV"
cp "$WORK"/{train,val,part_a_train,part_a_val}.jsonl "$WORK"/*.summary.json "$WORK"/build_summary.json \
   "$WORK"/map_report.json "$FINAL/"
STEPS=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["max_steps_for_1_epoch"])' "$WORK/build_summary.json")
sed -i "s/^  max_steps: .*/  max_steps: $STEPS          # ceil(train pairs \/ 16), set by run_build_v9.sh/" "$C"
echo "max_steps set to $STEPS"

echo "=== 5 entity tags $(date +%T)"
"$EV" cluster/tag_entities.py "$SSD/entity_tags/entities_v9.json" "$FINAL/train.jsonl" "$FINAL/val.jsonl" | head -n 20
cp "$SSD/entity_tags/entities_v9.json" "$FINAL/"
echo "=== PREP DONE $(date +%T)"
fi
[ "$STAGE" = prep ] && exit 0
[ -f "$FINAL/train.jsonl" ] && [ -f "$FINAL/entities_v9.json" ] || { echo "=== run the prep stage first"; exit 1; }
echo "=== 1 check download $(date +%T)"
for s in train val; do
  n=$(wc -l < "$DATA/splits/$s/manifest.jsonl"); w=$(find "$DATA/splits/$s" -name '*.wav' | wc -l)
  echo "$s: $n rows, $w wavs (expect 2 per row)"
  [ "$w" -eq $((2 * n)) ] || { echo "=== DOWNLOAD INCOMPLETE for $s: rerun cluster/download_v9.sh"; exit 1; }
done


echo "=== 6 validate + token cache (GPU) $(date +%T)"
lora validate --config "$C" > "$WORK/validate.log" 2>&1 || { echo "=== VALIDATE FAILED (see $WORK/validate.log)"; tail -n 30 "$WORK/validate.log"; exit 1; }
tail -n 5 "$WORK/validate.log"
lora prepare-tokens --config "$C" > "$WORK/prepare_tokens.log" 2>&1 || { echo "=== PREPARE-TOKENS FAILED"; tail -n 30 "$WORK/prepare_tokens.log"; exit 1; }
tail -n 15 "$WORK/prepare_tokens.log"

echo "=== 7 back up token cache to HOME $(date +%T)"
CACHE="$SSD/cache/mimi_tokens_v9_final"
du -sh "$CACHE"
KB=$(du -sk "$CACHE" | cut -f1)
if [ "$KB" -gt 12000000 ]; then echo "cache > 12 GB: NOT copied to HOME (80 GB team quota); back it up to the Hub instead"; else
mkdir -p "$HOME/sarvam_v7_data/v9/cache_backup"
tar -C "$SSD/cache" -cf "$HOME/sarvam_v7_data/v9/cache_backup/mimi_tokens_v9_final.tar" mimi_tokens_v9_final
ls -l "$HOME/sarvam_v7_data/v9/cache_backup/"; fi
df -h "$HOME" | tail -n 1
echo "=== BUILD DONE $(date +%T) (training NOT started)"
