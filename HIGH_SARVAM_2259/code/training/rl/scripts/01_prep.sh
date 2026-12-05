#!/usr/bin/env bash
# Phase A/B on the GPU node: tokens -> private results repo -> main manifest + Part A WAVs -> v9_best
# folder (merge if needed, sha256) -> mBERT links -> entities -> rl_clips.jsonl -> P1 -> uploads.
# Resumable: re-run the same command; finished stages are skipped. Ends with == SUMMARY ==.
#   cd ~/rl_job && bash scripts/01_prep.sh
set -euo pipefail
. "$(dirname "$0")/env.sh"
start_log prep
SUM="$(summary_file prep)"
DATA_S="$RL_SCRATCH/data"
MODEL_DIR="$RL_SCRATCH/models/v9_best"
in_roots "$DATA_S" "$MODEL_DIR" "$RL_SCRATCH/upload_start" "$RL_ROOT/data" "$RL_ROOT/tests" "$RL_ROOT/weights/start"
mkdir -p "$DATA_S" "$RL_ROOT/data" "$RL_ROOT/tests" "$RL_ROOT/weights/start"
if ! deadline_ok "$DEADLINE_PREP"; then mark FAIL deadline "DEADLINE_PREP $DEADLINE_PREP has passed"; print_summary; exit 1; fi
[ -f "$RL_ROOT/configs/venv.txt" ] || { echo "run scripts/setup_env.sh first"; exit 1; }
fail() { mark FAIL "$1" "$2"; print_summary; exit 1; }

# 1. accounts + results repo
users="$("$PY" -m rl.hub check 2>&1)" || fail tokens "$(echo "$users" | tail -n 1 | sed 's/hf_[A-Za-z0-9]*/hf_***/g')"
mark PASS tokens "$(echo "$users" | grep -o 'user=[^ ]*' | tr '\n' ' ')"
repo_guard

# 2. main manifest, val suite, Part A audio (download runs in the background while the GPU merges)
"$PY" -m rl.prep manifest || fail main_manifest "see log"
mark PASS main_manifest "$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["file"], d["rows"], "rows")' "$RL_ROOT/inputs/main_manifest_revision.json")"
"$PY" -m rl.prep suite || fail suite "see log"
mark PASS suite "$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["n"], "clips, rebuilt" if d["rebuilt"] else "clips, frozen copy", d["strata"])' "$RL_ROOT/data/suite_meta.json")"
"$PY" -m rl.prep noise-index
( "$PY" -m rl.prep audio --workers 16 > "$RL_ROOT/logs/prep_audio.log" 2>&1; echo $? > "$DATA_S/audio.rc" ) &
AUDIO_PID=$!

# 3. v9_best model folder (existing merged file, or base + dep040 adapter merged here)
if [ ! -f "$MODEL_DIR/start_weights.json" ]; then
  "$PY" -m rl.weights build "$MODEL_DIR" || fail v9_best "weights build failed (see log)"
fi
SHA="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["sha256"])' "$MODEL_DIR/start_weights.json")"
cp "$MODEL_DIR/start_weights.json" "$RL_ROOT/weights/start/start_weights.json"
echo "$SHA  model.safetensors" > "$RL_ROOT/weights/start/model.safetensors.sha256"
if [ ! -f "$RL_ROOT/weights/start/model.safetensors" ]; then
  # RL_ROOT on the GPU node's SSD (/mnt/localssd/$USER/rl_job): a hard link, no extra space.
  # RL_ROOT in $HOME: a real copy (guarded: quota + at most 2 merged copies in $HOME).
  if ! ln "$MODEL_DIR/model.safetensors" "$RL_ROOT/weights/start/model.safetensors" 2>/dev/null; then
    disk_guard "$RL_ROOT/weights/start" "$MODEL_DIR/model.safetensors" "v9_best start copy" --home-copy
    cp "$MODEL_DIR/model.safetensors" "$RL_ROOT/weights/start/model.safetensors.partial" \
      && mv "$RL_ROOT/weights/start/model.safetensors.partial" "$RL_ROOT/weights/start/model.safetensors"
  fi
fi
cp "$MODEL_DIR/config.json" "$RL_ROOT/weights/start/config.json"
mark INFO disk "$("$PY" -m rl.safety report)"
mark PASS v9_best "sha256 $SHA ($(python3 -c 'import json,sys; r=json.load(open(sys.argv[1]))["recipe"]; s=r.get("source") or {}; print(r["kind"], "| scaling", r.get("scaling"), r.get("scaling_source", ""), "| from", s.get("repo", "rl.env path"), (s.get("revision") or "")[:8], s.get("note", ""))' "$MODEL_DIR/start_weights.json"))"

# 4. wait for the audio, then mBERT links (GPU)
wait "$AUDIO_PID" || true
[ "$(cat "$DATA_S/audio.rc" 2>/dev/null)" = "0" ] || fail part_a_audio "$(tail -n 2 "$RL_ROOT/logs/prep_audio.log")"
mark PASS part_a_audio "$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["present"], "/", d["needed"], "WAVs")' "$RL_ROOT/data/audio_report.json")"
if [ ! -s "$DATA_S/links.jsonl" ] || ! grep -q "ALIGN MAP DONE" "$RL_ROOT/logs/prep_align.log" 2>/dev/null; then
  "$PY" -m rl.prep align-input
  "$PY" "$RL_ROOT/vendor/build_align_map.py" "$DATA_S/links.jsonl.partial" --input "$DATA_S/align_input.jsonl" \
    > "$RL_ROOT/logs/prep_align.log" 2>&1 || fail links "$(tail -n 3 "$RL_ROOT/logs/prep_align.log")"
  mv "$DATA_S/links.jsonl.partial" "$DATA_S/links.jsonl"
fi
cp "$DATA_S/links.jsonl" "$RL_ROOT/data/links.jsonl"
mark PASS links "$(tail -n 1 "$RL_ROOT/logs/prep_align.log")"

# 5. entities + per-clip reward data
"$PY" -m rl.prep entities || fail entities "see log"
"$PY" -m rl.prep clips --links "$RL_ROOT/data/links.jsonl" || fail rl_clips "see log"
mark PASS rl_clips "$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print({k: d[k] for k in ("rl_clips","suite_clips","drops","hours","with_negation","with_entities","deadlines_non_decreasing","links_coverage")})' "$RL_ROOT/data/prep_report.json")"

# 6. P1 merge / code-path reproduction (GPU)
if [ ! -f "$RL_ROOT/tests/P1.json" ] || ! grep -q '"pass": true' "$RL_ROOT/tests/P1.json"; then
  "$PY" -m rl.p1 "$MODEL_DIR" "$RL_ROOT/tests/P1.json" > "$RL_ROOT/logs/prep_p1.log" 2>&1 || true
fi
P1="$(python3 - "$RL_ROOT/tests/P1.json" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception as e:
    print("FAIL|no P1.json (" + str(e) + ")"); raise SystemExit
m = d.get("p1b_metrics", {})
print(("PASS" if d.get("pass") else "FAIL") + "|greedy mismatches %s/%s, sampled mismatches %s/%s, lag-check bad %s, "
      "chrF %.2f first %.2fs end %.2fs, vs v9_best eval within noise: %s, gen %s" % (
      d["p1a_greedy"]["n_mismatch"], d["p1a_greedy"]["n"], d["p1b_sampling"]["n_mismatch"], d["p1b_sampling"]["n"],
      d["p1c_consistency"]["bad"], m.get("chrf", float("nan")), m.get("first_word_s", float("nan")),
      m.get("end_offset_s", float("nan")), d.get("p1b_within_noise"), d["p1b_sampling"]["gen_config"]))
PY
)"
mark "${P1%%|*}" P1 "${P1#*|}"
[ "${P1%%|*}" = PASS ] || tail -n 25 "$RL_ROOT/logs/prep_p1.log"

# 7. uploads (background, token-scanned)
"$PY" -m rl.report readme
"$PY" -m rl.report status "A/B prep" "P1 ${P1%%|*}; v9_best sha256 ${SHA:0:12}"
STAGE="$RL_SCRATCH/upload_start"
mkdir -p "$STAGE"
for f in model.safetensors config.json; do ln -f "$MODEL_DIR/$f" "$STAGE/$f" 2>/dev/null || cp -L "$MODEL_DIR/$f" "$STAGE/$f"; done
cp "$RL_ROOT/weights/start/start_weights.json" "$RL_ROOT/weights/start/model.safetensors.sha256" "$STAGE/"
"$PY" - <<'PY'
import os
from pathlib import Path
from rl.hub import upload_background
R, S = Path(os.environ["RL_ROOT"]), Path(os.environ["RL_SCRATCH"])
for local, remote in [(R / "README.md", "README.md"), (R / "STATUS.md", "STATUS.md"), (R / "configs", "configs"),
                      (R / "inputs", "inputs"), (R / "data", "data"), (R / "tests", "tests"), (R / "logs", "logs/prep"),
                      (S / "upload_start", "weights/start")]:
    upload_background(local, remote, f"prep: {remote}")
print("uploads queued (logs/upload.log)")
PY
mark INFO uploads "queued in background: README, STATUS, configs, inputs, data, tests, logs, weights/start (see logs/upload.log)"
mark INFO next "paste this block; Ship 2 (02_smoke.sh) follows"
print_summary
