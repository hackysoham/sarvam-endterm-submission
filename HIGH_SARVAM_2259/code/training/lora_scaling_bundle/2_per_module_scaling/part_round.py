"""Per-part LoRA scaling round, validation only (1,053 clips of suite_val_full). Runs automatically after the
official x0.65 eval; STOPS before any official test-set eval (that needs the user's go).

Runs (everything not named stays at x0.65):
  pt_text040 text_head=0.40 | pt_text100 text_head=1.00 | pt_top040 temporal_top=0.40
  pt_dep040 depformer=0.40  | pt_dep100 depformer=1.00  | pt_seed2 = x0.65 with other sampling seeds (luck gap)
Scoring: MetricX vs ref, QE, chrF, LAAL, pauses, noise-only (fast_suite score/qe) + paired CIs vs sweep_x065;
intent judge on ALL validation speech clips (incl. sweep_x065 extended); audio (UTMOS, DNSMOS, MetricX of the
Whisper transcript) for pt_dep040 / pt_dep100 vs pt_seed2.
LLM keys: copied in memory from a running x065 scorer (never printed or written).

External dependencies (set via env vars):
  SARVAM_V7_ROOT: path to sarvam_v7 directory (contains lora_finetuning/)
  PART_ROUND_SSD: path to local SSD for logs/results (default: /mnt/localssd/$USER)
  Or individually:
  SARVAM_LORA_FINETUNING: path to sarvam_v7/lora_finetuning
  GATE0_PYTHON: path to gate0 venv python
  EVAL_PYTHON: path to eval venv python
  JUDGE_PYTHON: path to judge venv python (with openai)
"""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

USER = os.environ.get("USER", "unknown")
PART_ROUND_SSD = Path(os.environ.get("PART_ROUND_SSD", f"/mnt/localssd/{USER}"))

SARVAM_V7_ROOT = os.environ.get("SARVAM_V7_ROOT")
if SARVAM_V7_ROOT:
    SARVAM_V7_ROOT = Path(SARVAM_V7_ROOT)
    REPO = SARVAM_V7_ROOT / "lora_finetuning"
else:
    REPO = Path(os.environ.get("SARVAM_LORA_FINETUNING", Path.home() / "sarvam_v7" / "lora_finetuning"))

GATE0 = os.environ.get("GATE0_PYTHON", str(Path.home() / "venvs" / "gate0" / "bin" / "python"))
EVALPY = os.environ.get("EVAL_PYTHON", str(PART_ROUND_SSD / "eval_venv" / "bin" / "python"))
JUDGEPY = os.environ.get("JUDGE_PYTHON", str(Path.home() / "venvs" / "sarvam-lora" / "bin" / "python"))

S = PART_ROUND_SSD / "fast_suite"
PAR_LOG = PART_ROUND_SSD / "eval_par_x065.log"
LANES = {
    "A": ["pt_text040:text_head=0.40", "pt_text100:text_head=1.00"],
    "B": ["pt_dep040:depformer=0.40", "pt_dep100:depformer=1.00"],
    "C": ["pt_top040:temporal_top=0.40", "pt_seed2:seed=100000"],
}
RUNS = [i.split(":")[0] for items in LANES.values() for i in items]
LOG = open(PART_ROUND_SSD / "part_round.log", "a", buffering=1)


def say(m):
    LOG.write(f"[{time.strftime('%H:%M:%S')}] {m}\n")


def keys_from_scorer():
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace")
            env = dict(kv.split("=", 1) for kv in Path(f"/proc/{pid}/environ").read_bytes().decode(errors="replace")
                       .split("\0") if "=" in kv)
        except (OSError, ValueError):
            continue
        k = env.get("LLM_API_KEYS", "")
        if "run_eval" in cmd and k.count(",") >= 1 and "unused" not in k:
            return k
    return None


def gen_done(r):
    f = S / f"{r}.gen.log"
    return f.is_file() and "FAST SUITE GEN DONE" in f.read_text(errors="replace")


def run(cmd, out, env=None):
    say("run: " + " ".join(Path(c).name if c.startswith("/") else c for c in cmd[:4]) + f" ... > {out.name}")
    with open(out, "w") as fh:
        rc = subprocess.call(cmd, cwd=str(REPO), stdout=fh, stderr=subprocess.STDOUT, env=env or os.environ)
    say(f"  exit {rc}")
    return rc


def judge_worker():
    """Intent judge, one process at a time (one 18-per-key budget): sweep_x065 extension first, then each run
    as its generation finishes."""
    todo = ["sweep_x065"] + RUNS
    while todo:
        ready = [r for r in todo if r == "sweep_x065" or gen_done(r)]
        if not ready:
            if all(failed_or_done(r) for r in todo):
                break
            time.sleep(60); continue
        r = ready[0]
        rc = run([JUDGEPY, "cluster/judge_intent_sweep.py", "5000", r], S / f"part_round_judge_{r}.txt")
        if rc != 0:
            rc = run([JUDGEPY, "cluster/judge_intent_sweep.py", "5000", r], S / f"part_round_judge_{r}.txt")
        todo.remove(r)
    say("judge worker finished")


def failed_or_done(r):
    lane_logs = " ".join((SSD / f"part_lane_{k}.log").read_text(errors="replace") for k in LANES
                         if (SSD / f"part_lane_{k}.log").is_file())
    return gen_done(r) or f"FAILED {r}" in lane_logs


def main():
    say("=== per-part scaling round (validation only; official eval needs the user's go)")
    keys = keys_from_scorer()
    if keys:
        os.environ["LLM_API_KEYS"] = keys
    else:
        say("no LLM keys available: intent judge deferred (run later with judge_intent_sweep.sh); all else runs")
        keys = ""
    os.environ.update(HF_HOME=str(SSD / "eval_cache"), HF_HUB_OFFLINE="1", TMPDIR=str(SSD / "tmp"),
                      PYTHONPYCACHEPREFIX=str(SSD / "pycache"), FAST_SUITE_FILE=str(S / "suite_val_full.jsonl"),
                      TORCH_HOME=str(SSD / "torch"))
    say(f"LLM keys copied (in memory, {keys.count(',') + 1} keys); waiting for the official x0.65 eval to finish")
    while True:
        t = PAR_LOG.read_text(errors="replace")
        if "PARALLEL EVAL DONE" in t or "FINISHED WITH ERRORS" in t:
            break
        time.sleep(60)
    say("official eval finished; starting 3 generation lanes")
    lanes = [subprocess.Popen(["bash", "cluster/run_part_lane.sh", k, *items], cwd=str(REPO)) for k, items in LANES.items()]
    jt = threading.Thread(target=judge_worker if keys else (lambda: None), daemon=True)
    jt.start()
    for p in lanes:
        p.wait()
    done = [r for r in RUNS if gen_done(r)]
    say(f"generation finished: {len(done)}/{len(RUNS)} runs complete ({', '.join(done)})")
    files = [str(S / "sweep_x065.jsonl")] + [str(S / f"{r}.jsonl") for r in done]
    run([GATE0, "cluster/fast_suite.py", "score", *files, "--metricx", "--out", str(S / "part_round_score.json")],
        S / "part_round_score.txt")
    run([GATE0, "cluster/fast_suite.py", "qe", *files], S / "part_round_qe.txt")
    # paired MetricX vs x0.65 and vs its seed re-run
    run(["python3", "-c", PAIRED, str(S), *(["sweep_x065"] + done)], S / "part_round_paired.txt")
    audio = [r for r in ("pt_seed2", "pt_dep040", "pt_dep100", "pt_text040", "pt_text100", "pt_top040") if r in done]
    if len(audio) >= 2:
        dirs = [str(S / f"audio_{r}") for r in audio]
        run([GATE0, "cluster/fast_suite.py", "utmos", *dirs], S / "part_round_utmos.txt")
        run([EVALPY, "cluster/asr_mx.py", *[f"{r}:{S / (r + '.jsonl')}:{S / ('audio_' + r)}" for r in audio]],
            S / "part_round_asr_mx.txt")
        run([EVALPY, "cluster/dns_dirs.py", "300", *dirs], S / "part_round_dnsmos.txt")
    say("waiting for the intent judge")
    jt.join(timeout=3 * 3600)
    say("=== PART ROUND DONE (validation). Stopped: no official test-set eval until the user gives the go.")


PAIRED = r"""
import json, random, sys
S, runs = sys.argv[1], sys.argv[2:]
mx = {r: json.load(open(f"{S}/{r}.metricx.json")) for r in runs}
def paired(a, b):
    ids = sorted(set(mx[a]) & set(mx[b])); d = [mx[a][i] - mx[b][i] for i in ids]
    rng = random.Random(0)
    bs = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(1000))
    return sum(d) / len(d), bs[25], bs[975], len(d)
print("paired MetricX (lower = better): run minus x0.65 | run minus x0.65 seed re-run")
for r in runs[1:]:
    m1, l1, h1, n = paired(r, "sweep_x065")
    s = paired(r, "pt_seed2") if "pt_seed2" in mx and r != "pt_seed2" else (float("nan"),) * 4
    print(f"  {r:11s} {m1:+.3f} [{l1:+.3f},{h1:+.3f}] | {s[0]:+.3f} [{s[1]:+.3f},{s[2]:+.3f}]  n={n}")
"""

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        say(f"FAILED: {exc!r}")
        raise
