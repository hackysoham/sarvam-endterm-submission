#!/usr/bin/env bash
# GPU-node half of eval_combo.sh (dep040 at audio temp 0.6; TAG dep040ta060). Based on eval_scaled_run.sh (secrets arrive in the environment only). Steps:
#   1. wait for the scale-curve lanes E/F and the 12-run sweep scorer (GPU free again)
#   2. intent judge for the curve points, in the background (API only, same keys)
#   3. official eval of v9 x$SCALE_TAG: 6 staggered streaming shards on the whole test set (sha 2910825e)
#   4. merge shards -> calibrated rebuild (0.0248 s, same as base / v7 / v9 fair runs) -> score everything
#   5. copy results to ~/eval_runs (SSD is node-local). No upload.
set -uo pipefail
SSD="/mnt/localssd/$USER"
TAG="${SCALE_TAG:-dep040ta060}"
LOG="$SSD/eval_x$TAG.log"
exec >> "$LOG" 2>&1
cd "$HOME/sarvam_v7/lora_finetuning"
say() { echo "[$(date +%T)] $*"; }

say "=== official eval of v9 x$TAG queued"
# 0. check every secret NOW (the user may walk away): HF token access + one judge call per LLM key
~/venvs/sarvam-lora/bin/python - <<'EOF' || { say "FAILED: secret check (re-run eval_scaled.sh)"; exit 1; }
import os, uuid
from huggingface_hub import HfApi
from openai import OpenAI
api = HfApi(token=os.environ["HF_TOKEN"])
api.dataset_info("team2-2-59/sarvam-midterm-dataset"); print("HF token: evaluation dataset readable", flush=True)
api_it = HfApi(token=os.environ["HF_TOKEN_IT"])
api_it.model_info("ai4bharat/indictrans2-indic-en-1B"); print("HF token 2: IndicTrans2 readable", flush=True)
for i, k in enumerate(os.environ["LLM_API_KEYS"].split(","), 1):
    c = OpenAI(base_url="https://opencode.ai/inference/go/openai/v1", api_key=k, timeout=60, max_retries=1,
               default_headers={"x-opencode-session": str(uuid.uuid4())})
    r = c.chat.completions.create(model="deepseek-v4.1-flash", temperature=0, max_tokens=50,
                                  messages=[{"role": "user", "content": "Reply with the word ok."}])
    print(f"LLM key {i}: OK", flush=True)
EOF
say "all secrets checked"

say "waiting for the evaluation venv (login-node setup, log ~/eval_venv_setup.log)"
for i in $(seq 1 120); do   # up to 1 h
  grep -q "setup OK" ~/eval_venv_setup.log 2>/dev/null && [ -x evaluation/.venv/bin/python ] && break
  grep -qE "Traceback|ERROR:|No space|Disk quota" ~/eval_venv_setup.log 2>/dev/null && { say "FAILED: venv setup error"; exit 1; }
  sleep 30
done
grep -q "setup OK" ~/eval_venv_setup.log || { say "FAILED: venv not ready after 1 h"; exit 1; }
say "evaluation venv ready"

# 3-5. official evaluation
export PATH="$HOME/.local/bin:$PATH"
source ./setup.sh activate
export SHARDS="${SHARDS:-6}" TMPDIR="$SSD/tmp" PYTHONPYCACHEPREFIX="$SSD/pycache"
say "=== v9 x$TAG official evaluation, all 1998 test clips, $SHARDS shards"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
uv run --no-sync --env-file .env.run python - <<'EOF'
import json, os, shutil, subprocess, sys, time
from pathlib import Path
from sarvam_lora_sft.config import load_config
from sarvam_lora_sft.evaluation import (check_ready, collect_secrets, eval_command, evaluation_section,
                                        preflight_tokens, prepare_model_folder, run_evaluation, test_id_info)

def say(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

TAG = os.environ.get("SCALE_TAG", "dep040ta060")
SSD = Path(f"/mnt/localssd/{os.environ['USER']}")
OUT = SSD / "eval_runs"
test_file = os.path.expanduser("~/sarvam_v7_data/splits/test.jsonl")
os.environ["EVAL_TEST_IDS"] = test_file
assert sum(1 for l in open(test_file, encoding="utf-8") if l.strip()) == 1998
# inference-only twin of v9_full.yaml (same model, LoRA rank/scaling, assets) - see make_v9_eval_config.py
config = load_config("configs/variants/v9_eval.yaml")
config["evaluation"]["out_root"] = str(OUT)
check_ready(config)
secrets = collect_secrets(isatty=lambda: False)
for line in preflight_tokens(config, secrets, None):
    say("token check OK: " + line)
ids = test_id_info(config)
say(f"test IDs: {ids['count_evaluated']} of {ids['count_in_file']}, sha {ids['sha256'][:8]}")
assert ids["sha256"][:8] == "2910825e", "test-ID file differs from the base run's: comparison would not be fair"
ckpt = str(SSD / f"lora_runs/sarvam_v7/v9_full/checkpoints/v9s1500_x{TAG}")
src = json.load(open(Path(ckpt) / "SCALED_FROM.json"))
say(f"adapter {ckpt}: {src}")
folder, label = prepare_model_folder(config, ckpt)
g = json.load(open(Path(folder) / "config.json"))["lm_gen_config"]
say(f"lm_gen_config in model folder: {g}")
assert g.get("temp") == 0.6, "audio temperature is not 0.6: stopping before any generation"
RUN = f"v9x{TAG}_{ids['sha256'][:8]}"
CAL = f"v9x{TAG}_cal_{ids['sha256'][:8]}"
say(f"model {label} ({folder}) -> raw run {RUN}, calibrated run {CAL}")
say(f"judge: {os.environ.get('LLM_CONCURRENCY')} parallel, {len(os.environ.get('LLM_API_KEYS', '').split(','))} keys")

section = evaluation_section(config)
n = int(os.environ["SHARDS"])
eval_dir = Path(section.get("eval_dir") or "evaluation").expanduser().resolve()
logs = OUT / "logs"
logs.mkdir(parents=True, exist_ok=True)
cmd = eval_command(config, folder, RUN)
procs = []
for k in range(n):
    env = {**os.environ, **secrets, "PYTHONUNBUFFERED": "1", "SARVAM_EVAL_SHARD": f"{k}/{n}"}
    log = logs / f"shard_{RUN}_{k}of{n}.out"
    procs.append((k, log, subprocess.Popen(cmd, cwd=str(eval_dir), env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)))
    say(f"shard {k}/{n} started, log {log}")
    while procs[-1][2].poll() is None and "Stage A:" not in log.read_text(errors="replace"):
        time.sleep(10)
    if procs[-1][2].poll() not in (None, 0):
        sys.exit(f"shard {k} failed early, see {log}")
    if k == 0:
        t0 = time.time()      # the model-load line comes after "Stage A:"; wait for it (max 20 min)
        while procs[-1][2].poll() is None and "lm_gen_config=" not in log.read_text(errors="replace") and time.time() - t0 < 1200:
            time.sleep(10)
        txt = log.read_text(errors="replace")
        ok = "lm_gen_config=" in txt and "'temp': 0.6" in txt.split("lm_gen_config=", 1)[1][:200]
        say("shard 0 loaded with audio temp 0.6: " + ("CONFIRMED" if ok else "NOT CONFIRMED - stopping"))
        if not ok:
            procs[-1][2].kill(); sys.exit("temperature check failed")
        # parallel scorer: copies secrets from the shard run_eval processes, scores chunks, merges, final summary
        subprocess.Popen(["bash", "cluster/eval_par.sh"], env={**os.environ, "SCALE_TAG": TAG}, start_new_session=False)
        say("eval_par.py started (log eval_par_x" + TAG + ".log)")
failed = [(k, str(log)) for k, log, p in procs if p.wait() != 0]
if failed:
    sys.exit(f"shards failed: {failed}")
say("all shards done; scoring continues in eval_par.py")
EOF
rc=$?
say "waiting for eval_par.py to finish"
while pgrep -f "cluster/eval_par.py" > /dev/null; do sleep 60; done
grep -q "=== PARALLEL EVAL DONE" "$SSD/eval_par_x$TAG.log" && rc=0 || rc=1
[ $rc -eq 0 ] && say "=== OFFICIAL EVAL x$TAG DONE" || say "=== OFFICIAL EVAL x$TAG FAILED (rc $rc)"
