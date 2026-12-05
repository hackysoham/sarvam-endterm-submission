#!/usr/bin/env bash
# Stage A only (the 6 streaming shards) for the official x<TAG> eval, offline from the cached test set.
# Shards never use the LLM or download anything, so no real secrets are needed here (placeholders satisfy
# run_eval's startup check; HF offline mode). Same eval command/settings as eval_scaled_run.sh otherwise.
# All scoring is done by eval_live.py, which holds the real secrets in memory.
#   setsid nohup srun --jobid=6976 --overlap bash cluster/eval_shards_only.sh > /dev/null 2>&1 &
set -uo pipefail
SSD="/mnt/localssd/$USER"
TAG="${SCALE_TAG:-065}"
exec >> "$SSD/eval_x$TAG.log" 2>&1
cd "$HOME/sarvam_v7/lora_finetuning"
export PATH="$HOME/.local/bin:$PATH"
source ./setup.sh activate
export SHARDS=6 TMPDIR="$SSD/tmp" PYTHONPYCACHEPREFIX="$SSD/pycache" SCALE_TAG="$TAG"
echo "[$(date +%T)] === x$TAG shards only (offline, placeholder secrets; scoring by eval_live.py)"
uv run --no-sync --env-file .env.run python - <<'EOF'
import os, subprocess, sys, time
from pathlib import Path
from sarvam_lora_sft.config import load_config
from sarvam_lora_sft.evaluation import eval_command, evaluation_section, prepare_model_folder, test_id_info
def say(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
TAG = os.environ["SCALE_TAG"]
SSD = Path(f"/mnt/localssd/{os.environ['USER']}")
os.environ["EVAL_TEST_IDS"] = os.path.expanduser("~/sarvam_v7_data/splits/test.jsonl")
config = load_config("configs/variants/v9_eval.yaml")
config["evaluation"]["out_root"] = str(SSD / "eval_runs")
config["evaluation"]["extra_args"] = ["--offline"]
ids = test_id_info(config)
assert ids["sha256"][:8] == "2910825e"
folder, label = prepare_model_folder(config, str(SSD / f"lora_runs/sarvam_v7/v9_full/checkpoints/v9s1500_x{TAG}"))
RUN = f"v9x{TAG}_{ids['sha256'][:8]}"
say(f"model {label} ({folder}) -> {RUN}, test IDs {ids['count_evaluated']} sha {ids['sha256'][:8]}")
cmd = eval_command(config, folder, RUN)
eval_dir = Path(evaluation_section(config).get("eval_dir") or "evaluation").expanduser().resolve()
logs = SSD / "eval_runs" / "logs"; logs.mkdir(parents=True, exist_ok=True)
base_env = {k: v for k, v in os.environ.items() if k not in ("LLM_API_KEY", "LLM_API_KEYS", "HF_TOKEN", "HF_TOKEN_IT")}
base_env.update(HF_TOKEN="hf_offline_placeholder", LLM_API_KEY="unused-stage-a-only", HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
n = 6
procs = []
for k in range(n):
    log = logs / f"shard_{RUN}_{k}of{n}.out"
    procs.append((k, log, subprocess.Popen(cmd, cwd=str(eval_dir), env={**base_env, "SARVAM_EVAL_SHARD": f"{k}/{n}"},
                                           stdout=open(log, "w"), stderr=subprocess.STDOUT)))
    say(f"shard {k}/{n} started, log {log}")
    while procs[-1][2].poll() is None and "Stage A:" not in log.read_text(errors="replace"):
        time.sleep(10)
    if procs[-1][2].poll() not in (None, 0):
        say(f"shard {k} failed early, see {log}")
        for _, _, p in procs:
            p.kill()
        sys.exit(1)
failed = [k for k, log, p in procs if p.wait() != 0]
say(f"all shards finished; failed: {failed}" if failed else "all 6 shards done (scoring continues in eval_live.py)")
sys.exit(1 if failed else 0)
EOF
