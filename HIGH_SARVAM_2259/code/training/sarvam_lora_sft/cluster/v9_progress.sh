#!/usr/bin/env bash
# One-shot progress snapshot of the v9 chain (fetch -> build -> train), drawn as bars.
exec python3 - <<'PY'
import json, os, re, subprocess, time
from pathlib import Path
S = Path(os.path.expandvars("/mnt/localssd/$USER"))
W = 34

def bar(done, total, extra=""):
    f = 0 if not total else min(1.0, done / total)
    n = int(round(f * W))
    return f"[{'#' * n}{'.' * (W - n)}] {f*100:5.1f}%  {extra}"

def tail(p, n=200):
    try:
        return p.read_text(errors="replace").splitlines()[-n:]
    except OSError:
        return []

print(f"v9 progress   node time {time.strftime('%H:%M:%S')}\n")
# 1 download
fl = tail(S / "v9_fetch.log")
last = next((l for l in reversed(fl) if "downloaded" in l), "")
m = re.search(r"downloaded (\d+)/(\d+) \((\d+)/min\), failed (\d+), ~(\d+) min left", last)
if any("FETCH COMPLETE" in l for l in fl):
    print("1 Download      " + bar(1, 1, "complete"))
elif m:
    d, t, r, f, left = map(int, m.groups())
    print("1 Download      " + bar(d, t, f"{d}/{t} files  {r}/min  failed {f}  ~{left} min left"))
else:
    print("1 Download      " + bar(0, 1, "starting"))
# 2 build prep
bl = tail(S / "v9_build.log", 400)
txt = "\n".join(bl)
prep_steps = ["=== 2 text->MFA", "=== 3 word links", "=== 4 silence plans", "=== 5 entity tags", "=== PREP DONE"]
k = sum(1 for s in prep_steps if s in txt)
print("2 Prep          " + bar(k, len(prep_steps), "done" if k == len(prep_steps) else prep_steps[min(k, 4)][4:]))
# 3 token cache
cache = S / "cache/mimi_tokens_v9_final"
clean_total, var_total = 33587 + 1095, 33587 * 2
clean = sum(1 for _ in cache.glob("*.safetensors")) if cache.exists() else 0
aug = sum(1 for _ in (cache / "augmented").glob("*.pt")) if (cache / "augmented").exists() else 0
if "=== BUILD DONE" in txt:
    status = "complete (backed up)"
elif "=== 7 back up" in txt:
    status = "backing up to home"
elif "=== 6 validate" in txt:
    status = f"clean {clean}/{clean_total}  noisy {aug}/{var_total}"
else:
    status = "waits for the download"
print("3 Token cache   " + bar(clean + aug, clean_total + var_total, status))
for bad in ("FAILED", "INCOMPLETE", "waiter: build reported", "Traceback"):
    if bad in txt:
        print("   !! build log mentions:", bad)
# 4 training
run = S / "lora_runs/sarvam_v7/v9_full"
tl = tail(run / "logs/train.jsonl", 50)
vl = tail(run / "logs/validation.jsonl", 50)
fulllog = "\n".join(tail(S / "v9_full.log", 50))
max_steps = 2100
if tl:
    rows = [json.loads(l) for l in tl if l.strip().startswith("{")]
    r = rows[-1]
    step = int(r["global_step"])
    eta = ""
    if len(rows) >= 2 and rows[-1].get("timestamp_utc") and rows[0].get("timestamp_utc"):
        from datetime import datetime
        t0 = datetime.fromisoformat(rows[0]["timestamp_utc"]); t1 = datetime.fromisoformat(rows[-1]["timestamp_utc"])
        ds = int(rows[-1]["global_step"]) - int(rows[0]["global_step"])
        if ds > 0:
            sps = (t1 - t0).total_seconds() / ds
            eta = f"  {sps:.1f} s/step  ~{(max_steps - step) * sps / 3600:.1f} h left"
    print("4 Training      " + bar(step, max_steps, f"step {step}/{max_steps}  text loss {r.get('text_loss', float('nan')):.3f}{eta}"))
    if vl:
        v = [json.loads(l) for l in vl if l.strip().startswith("{")]
        best = min(v, key=lambda x: x["total_loss"])
        print(f"   validation: last step {v[-1]['global_step']} total {v[-1]['total_loss']:.3f} "
              f"(text {v[-1]['text_loss']:.3f})  best step {best['global_step']} total {best['total_loss']:.3f}")
    ck = sorted(p.name for p in (run / "checkpoints").glob("step_*")) if (run / "checkpoints").exists() else []
    print(f"   checkpoints: {len(ck)}" + (f" (latest {ck[-1]})" if ck else ""))
elif "v9 train start" in fulllog:
    print("4 Training      " + bar(0, 1, "starting (loading model / first steps)"))
else:
    print("4 Training      " + bar(0, 1, "starts automatically after the token cache"))
if "TRAIN FAILED" in fulllog or "NOT training" in fulllog:
    print("   !! training log:", [l for l in fulllog.splitlines() if "FAILED" in l or "NOT" in l][-1])
if "V9 FULL DONE" in fulllog:
    print("   training complete")
try:
    g = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
                       capture_output=True, text=True, timeout=10).stdout.strip()
    print(f"\nGPU: {g}")
except Exception:
    pass
PY
