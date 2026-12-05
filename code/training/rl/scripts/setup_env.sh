#!/usr/bin/env bash
# Run on the GPU node (inside ~/bin/gpu-attach): picks the Python env, adds missing light packages
# to ~/rl_job/.pydeps (team venvs are NOT modified), verifies both HF tokens (usernames only) and
# discovers the v9_best weights / base assets / val suite. Resumable; ends with == SUMMARY ==.
#   cd ~/rl_job && bash scripts/setup_env.sh
set -euo pipefail
. "$(dirname "$0")/env.sh"
start_log setup_env
rm -f "$(summary_file setup_env)"

# 1. secrets file
if [ -f "$HOME/.rl_secrets" ] && [ "$(stat -c %a "$HOME/.rl_secrets")" = "600" ]; then
  mark PASS secrets "$HOME/.rl_secrets present, mode 600"
else
  mark FAIL secrets "run: bash scripts/save_rl_secrets.sh (login node)"
fi

# 2. pick the venv: must import moshi==0.2.13 + torch with CUDA; prefer the most complete one
score_venv() {
  "$1/bin/python" - <<'PY' 2>/dev/null
import importlib, importlib.metadata as md
assert md.version("moshi") == "0.2.13"
import torch
assert torch.cuda.is_available()
s = 10
for m in ("transformers", "soundfile", "soxr", "safetensors", "huggingface_hub", "sacrebleu", "spacy", "scipy", "wandb"):
    try:
        importlib.import_module(m); s += 1
    except Exception:
        pass
print(s, torch.__version__)
PY
}
best=""; best_score=0
cands=("${VENV:-}" "$HOME/sarvam_v7/lora_finetuning/evaluation/.venv" "$HOME/venvs/sarvam-lora" "$HOME/sarvam_v7/lora_finetuning/.venv")
for v in "${cands[@]}"; do
  [ -n "$v" ] && [ -x "$v/bin/python" ] || continue
  if out="$(score_venv "$v")"; then
    say "venv $v: score ${out% *}, torch ${out#* }"
    if [ "${out% *}" -gt "$best_score" ]; then best="$v"; best_score="${out% *}"; fi
  else
    say "venv $v: unusable (no moshi 0.2.13 / torch / CUDA)"
  fi
done
if [ -z "$best" ]; then
  mark FAIL venv "no venv imports moshi==0.2.13 + torch with CUDA; set VENV in configs/rl.env"
  print_summary; exit 1
fi
echo "$best" > "$RL_ROOT/configs/venv.txt"
VENV="$best"; PY="$VENV/bin/python"; export VENV PY
mark PASS venv "$VENV ($("$PY" -c 'import torch, moshi; print("torch", torch.__version__, "moshi", moshi.__version__)'))"

# 3. light packages missing from that venv -> .pydeps (no-deps installs; never shadows numpy/torch)
need=()
for spec in "sacrebleu:sacrebleu portalocker tabulate colorama" "regex:regex" "scipy:scipy" "soxr:soxr" \
            "soundfile:soundfile" "pytest:pytest pluggy iniconfig" "rapidfuzz:rapidfuzz"; do
  mod="${spec%%:*}"; pkgs="${spec#*:}"
  if ! "$PY" -c "import $mod" 2>/dev/null; then read -r -a _p <<< "$pkgs"; need+=("${_p[@]}"); fi
done
if [ "${#need[@]}" -gt 0 ]; then
  say "installing into .pydeps: ${need[*]}"
  "$PY" -m pip install --quiet --no-deps --target "$RL_ROOT/.pydeps" "${need[@]}" \
    && mark PASS extras "installed ${need[*]}" || mark FAIL extras "pip install --target .pydeps ${need[*]} failed"
else
  mark PASS extras "nothing missing"
fi
"$PY" -c "import sacrebleu, scipy, soundfile, soxr; print('extras import OK')" || mark FAIL extras_import "see log"
"$PY" -c "import wandb" 2>/dev/null && mark INFO wandb "available (offline)" || mark INFO wandb "missing: metrics go to logs/*.jsonl only"
"$PY" -c "import spacy; spacy.load('en_core_web_lg')" 2>/dev/null && mark INFO spacy "en_core_web_lg OK" \
  || mark INFO spacy "en_core_web_lg missing: uncovered clips get number entities only"

# 4. tokens (usernames only)
if [ -f "$HOME/.rl_secrets" ]; then
  if users="$("$PY" -m rl.hub check 2>&1)"; then
    mark PASS tokens "$(echo "$users" | grep -o 'user=[^ ]*' | tr '\n' ' ')"
    repo_guard
  else
    mark FAIL tokens "$(echo "$users" | tail -n 1 | sed 's/hf_[A-Za-z0-9]*/hf_***/g')"
  fi
fi

# 5. discovery: v9_best, base assets, val suite, count_negations.py
"$PY" -m rl.weights discover > "$RL_ROOT/logs/discovered.txt" 2>&1 || true
"$PY" - <<'PY'
import json, os
d = json.load(open(os.path.join(os.environ["RL_ROOT"], "configs/discovered.json")))
for k in ("merged_v9best", "dep040_adapters", "base_checkpoints", "fast_suite_files", "count_negations"):
    print(f"  {k}: {d.get(k)}")
print("  env_run:", json.dumps(d.get("env_run")))
PY
# 5a. the v9_best repo named by the user (read-only, HF_TOKEN_RESULTS, pinned commit): list + metadata
if [ -f "$HOME/.rl_secrets" ]; then
  if "$PY" -m rl.v9hub inspect > "$RL_ROOT/logs/v9hub_inspect.txt" 2>&1; then
    sed -n '1,80p' "$RL_ROOT/logs/v9hub_inspect.txt"
    mark PASS v9_repo "$(head -n 1 "$RL_ROOT/logs/v9hub_inspect.txt" | cut -c1-120); $(grep -m1 '^weights:' "$RL_ROOT/logs/v9hub_inspect.txt" | cut -c1-200)"
  else
    sed 's/hf_[A-Za-z0-9]*/hf_***/g' "$RL_ROOT/logs/v9hub_inspect.txt" | tail -n 30
    mark FAIL v9_repo "cannot use namang34/sarvam-hibiki-v9-lora-dep040-ta060 as expected: see logs/v9hub_inspect.txt (ask the user)"
  fi
fi
# 5b. pick: explicit V9_BEST_* paths > the repo (a local copy only if sha256-identical); scaling + sampling checks
"$PY" - <<'PY' && mark PASS v9best_source "$(cat "$RL_ROOT/logs/v9best_pick.txt")" || mark FAIL v9best_source "$(tail -n 1 "$RL_ROOT/logs/v9best_pick.err" 2>/dev/null | cut -c1-300)"
import json, os, sys
from pathlib import Path
R = os.environ["RL_ROOT"]
err = open(os.path.join(R, "logs/v9best_pick.err"), "w")
try:
    from rl.weights import _scaling_for, resolve_inputs
    d = json.load(open(os.path.join(R, "configs/discovered.json")))
    p = resolve_inputs(d)
    plan = p.get("hub_plan")
    if plan:
        w, hub = plan["hub"]["weights"], plan["hub"]
        s = f"{plan['kind']} from {hub['repo']}@{hub['revision'][:8]}:{w['path']} ({plan['note']})"
        if plan["kind"] == "adapter":
            sc = _scaling_for(Path(hub["meta_dir"]) / w["path"], [hub["meta_dir"]])
            s += f"; LoRA scaling {sc[0]} ({sc[1]}); base={p['base']}"
        want = float(os.environ.get("RL_AUDIO_TEMP") or 0.6)
        for k, g in hub.get("sampling_in_repo", {}).items():
            t = g.get("temp", g.get("temperature"))
            if t is not None and abs(float(t) - want) > 1e-9:
                raise SystemExit(f"repo sampling {k} has audio temp {t}, rl.env RL_AUDIO_TEMP={want}: ask the user")
            s += f"; repo sampling {k}={json.dumps(g)}"
    else:
        s = (f"merged={p['merged']}" if p["merged"] else f"adapter={p['adapter']} base={p['base']}") + " (from rl.env)"
    open(os.path.join(R, "logs/v9best_pick.txt"), "w").write(s)
    print(s)
except SystemExit as e:
    print(e, file=err); print(e); sys.exit(1)
PY

# 5b. official eval pipeline (RL_FINAL_EVAL §3): read-only discovery of the v9xdep040ta060 launcher/settings
if "$PY" -m rl.official_eval discover > "$RL_ROOT/logs/official_eval_discover.txt" 2>&1; then
  sed -n '1,60p' "$RL_ROOT/logs/official_eval_discover.txt"
  "$PY" - <<'PY' || true
import json, os
from rl.common import Summary
d = json.load(open(os.path.join(os.environ["RL_ROOT"], "configs/official_eval.json")))
S = Summary(os.path.join(os.environ["RL_ROOT"], "logs/setup_env_summary.json"))
mark = S.add
ti = d.get("test_ids", {})
mark("PASS" if ti.get("ok") else "FAIL", "official_test_ids", f"{ti.get('count')} ids sha {ti.get('sha256')}")
mark("INFO", "official_pipeline", f"venv={d['eval_venv']} yaml={bool(d['v9_eval_yaml'])} "
     + " ".join(f"{k}={'same' if v['same_as_local_copy'] else 'DIFF' if v['same_as_local_copy'] is False else 'missing'}"
                for k, v in d["files"].items()))
mark("INFO", "dep040ta060_launchers", ", ".join(d["launchers_dep040ta060"]) or "none found")
mark("INFO", "dep040ta060_loaded", (d["loaded_lines"] or ["no shard log with lm_gen_config found"])[0][-220:])
t = {k: v.get("duration_h") for k, v in d["timings"].items()}
mark("INFO", "official_eval_durations_h", json.dumps(t))
PY
else
  mark INFO official_pipeline "discovery failed: see logs/official_eval_discover.txt"
fi

# 6. resources + local tests
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
mark INFO resources "cpus $(nproc), mem $(free -g | awk '/Mem:/{print $2" GB, "$7" GB free"}'), ssd free $(df -h "$RL_SCRATCH" | awk 'NR==2{print $4}'), home free $(df -h "$HOME" | awk 'NR==2{print $4}')"
if "$PY" -c "import pytest" 2>/dev/null; then
  if "$PY" -m pytest -q -p no:cacheprovider tests > "$RL_ROOT/logs/setup_pytest.txt" 2>&1; then
    mark PASS unit_tests "$(tail -n 1 "$RL_ROOT/logs/setup_pytest.txt")"
  else
    mark FAIL unit_tests "$(tail -n 1 "$RL_ROOT/logs/setup_pytest.txt")"
  fi
fi
print_summary
grep -q '^FAIL' <(print_summary) && exit 1
echo "setup OK"
