#!/usr/bin/env bash
# GPU-node half of eval_scaled.sh (secrets arrive in the environment only). Steps:
#   1. wait for the scale-curve lanes E/F and the 12-run sweep scorer (GPU free again)
#   2. intent judge for the curve points, in the background (API only, same keys)
#   3. official eval of v9 x$SCALE_TAG: 6 staggered streaming shards on the whole test set (sha 2910825e)
#   4. merge shards -> calibrated rebuild (0.0248 s, same as base / v7 / v9 fair runs) -> score everything
#   5. copy results to ~/eval_runs (SSD is node-local). No upload.
set -uo pipefail
SSD="/mnt/localssd/$USER"
TAG="${SCALE_TAG:-065}"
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
say "evaluation venv ready; waiting for the scale-curve runs to finish"
for i in $(seq 1 480); do   # up to 4 h
  lanes=0; for l in E F; do grep -q "=== LANE $l DONE" "$SSD/scale_lane_$l.log" 2>/dev/null && lanes=$((lanes+1)); done
  scored=0; tail -n 1 "$SSD/scale_score.log" 2>/dev/null | grep -q "=== SWEEP SCORED" \
    && grep -q "waiting for 12 complete runs" "$SSD/scale_score.log" && scored=1
  [ $lanes -eq 2 ] && [ $scored -eq 1 ] && break
  sleep 30
done
[ $lanes -eq 2 ] && [ $scored -eq 1 ] || { say "FAILED: curve runs not finished after 4 h"; exit 1; }
say "curve runs and sweep scoring done"

# 2. intent judge for all 12 sweep runs (cached runs are skipped), in the background
CURVE="sweep_base sweep_x100 sweep_x090 sweep_x085 sweep_x080 sweep_x075 sweep_x070 sweep_x065 sweep_x060 sweep_x055 sweep_x050 sweep_x040"
( ~/venvs/sarvam-lora/bin/python cluster/judge_intent_sweep.py 500 $CURVE > "$SSD/judge_curve.log" 2>&1 \
  && echo "[$(date +%T)] curve judge done" || echo "[$(date +%T)] curve judge FAILED (see judge_curve.log)" ) &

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

TAG = os.environ.get("SCALE_TAG", "065")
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
failed = [(k, str(log)) for k, log, p in procs if p.wait() != 0]
if failed:
    sys.exit(f"shards failed: {failed}")
raw = OUT / RUN
nrec = sum(1 for k in range(n) for _ in open(raw / "shards" / str(k) / "per_record_results.jsonl"))
say(f"all {n} shards done; {nrec} records")
assert nrec == 1998, "expected 1998 records"

merged = OUT / f"{RUN}_merged"
shutil.rmtree(merged, ignore_errors=True)
(merged / "traces").mkdir(parents=True)
with open(merged / "per_record_results.jsonl", "w") as pr, open(merged / "traces/stage_a_streaming.jsonl", "w") as tr:
    for k in range(n):
        d = raw / "shards" / str(k)
        pr.write((d / "per_record_results.jsonl").read_text())
        tr.write((d / "traces" / "stage_a_streaming.jsonl").read_text())
dst = OUT / CAL
shutil.rmtree(dst, ignore_errors=True)
r = subprocess.run([sys.executable, "cluster/rebuild_calibrated.py", str(merged), str(dst), "0.0248"], capture_output=True, text=True)
say("rebuild: " + (r.stdout.strip() or r.stderr.strip()[-500:]))
if r.returncode != 0 or not (dst / "REBUILT_FROM").is_file():
    sys.exit("calibrated rebuild failed")

say(f"scoring {CAL}")
result = run_evaluation(config, checkpoint=ckpt, run_name=CAL, secrets=secrets)
say("scored: " + json.dumps({k: str(v) for k, v in result.items() if k in ("consolidated_results", "results_tarball", "returncode")}))
keep = Path.home() / "eval_runs" / CAL
keep.mkdir(parents=True, exist_ok=True)
for f in ("consolidated_results.json", "per_record_results.jsonl"):
    if (dst / f).is_file():
        shutil.copy2(dst / f, keep / f)
say(f"results copied to {keep}")
EOF
rc=$?
wait
[ $rc -eq 0 ] && say "=== OFFICIAL EVAL x$TAG DONE" || say "=== OFFICIAL EVAL x$TAG FAILED (rc $rc)"
