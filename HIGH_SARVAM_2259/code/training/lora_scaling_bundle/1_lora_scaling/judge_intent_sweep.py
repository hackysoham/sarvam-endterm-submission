"""I1 intent judge for the LoRA-scale sweep: the official run_eval I1 prompt, model, temperature and JSON
validation, applied to each run's TEXT STREAM on a fixed sample of validation clips (same clips, same
order, for every run). Transport outages are retried later and never scored as failures.
Keys come from the environment (hidden prompts in judge_intent_sweep.sh): LLM_API_KEYS="k1,k2,...".
  python cluster/judge_intent_sweep.py N_CLIPS RUN1 RUN2 ...   (RUN = fast_suite jsonl name without .jsonl)
Results: $JUDGE_SSD/fast_suite/judge_<RUN>.jsonl (cached per clip) and a summary table.

External dependencies (set via env vars):
  JUDGE_SSD: path to local SSD for cache/results (default: /mnt/localssd/$USER)
  Or individually:
  FAST_SUITE_DIR: path to fast_suite directory containing suite_val_full.jsonl
"""
import json
import os
import random
import re
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import openai
from openai import OpenAI

USER = os.environ.get("USER", "unknown")
JUDGE_SSD = Path(os.environ.get("JUDGE_SSD", f"/mnt/localssd/{USER}"))
FAST_SUITE_DIR = Path(os.environ.get("FAST_SUITE_DIR", JUDGE_SSD / "fast_suite"))

S = FAST_SUITE_DIR
SUITE = S / "suite_val_full.jsonl"
N = int(sys.argv[1])
RUNS = sys.argv[2:]
API_BASE, MODEL, TEMP, MAX_TOK, TIMEOUT = "https://opencode.ai/inference/go/openai/v1", "deepseek-v4.1-flash", 0.0, 16000, 120
FIELDS = ["speech_act", "negation", "condition", "roles", "corrected_value"]
SYSTEM = "You check whether a translation preserves the speaker's intent. You answer with JSON only."
USER = """Hindi source (what the speaker said):
{src}

English reference translation:
{ref}

English candidate (transcript of the system's spoken translation):
{hyp}

Compare the candidate with the source and reference. For each field answer true if the candidate preserves it, or if it does not apply to this text; answer false otherwise.
- "speech_act": what is asked, requested, refused, confirmed, stated or corrected stays the same (a question stays a question, a refusal stays a refusal)
- "negation": every negation is kept and no negation is added
- "condition": every condition (if / unless / otherwise / in case) is kept and attached to the right action
- "roles": who does what to whom is unchanged
- "corrected_value": where the speaker corrects themselves, the corrected value is given as fact, not the abandoned one

Ignore wording, punctuation, number format (25,000 = 25k) and fluency; judge only intent.
Answer with JSON only, one object per field with a boolean "ok" and a "reason" of at most 15 words:
{{"speech_act": {{"ok": true, "reason": "..."}}, "negation": {{"ok": true, "reason": "..."}}, "condition": {{"ok": true, "reason": "..."}}, "roles": {{"ok": true, "reason": "..."}}, "corrected_value": {{"ok": true, "reason": "..."}}}}"""

keys = [k.strip() for k in os.environ.get("LLM_API_KEYS", "").split(",") if k.strip()]
assert keys, "LLM_API_KEYS not set"
# opencode routes requests by session id (400 "missing x-opencode-session" without it); one id per key, as run_eval does
clients = [OpenAI(base_url=API_BASE, api_key=k, timeout=TIMEOUT, max_retries=0,
                  default_headers={"x-opencode-session": str(uuid.uuid4())}) for k in keys]
cap, cond, open_ = 18, threading.Condition(), {i: 0 for i in range(len(clients))}


def acquire():
    with cond:
        while True:
            free = [i for i in open_ if open_[i] < cap]
            if free:
                i = min(free, key=lambda i: open_[i]); open_[i] += 1
                return i
            cond.wait()


def release(i):
    with cond:
        open_[i] -= 1; cond.notify()


def chat(user):
    last = None
    for attempt in range(12):
        i = acquire()
        try:
            r = clients[i].chat.completions.create(model=MODEL, temperature=TEMP, max_tokens=MAX_TOK,
                                                   response_format={"type": "json_object"},
                                                   messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])
            return r.choices[0].message.content or ""
        except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError) as e:
            last = e
            time.sleep(min(120, 2 ** attempt + random.random()))
        finally:
            release(i)
    raise RuntimeError(f"outage: {last!r}")


def as_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("true", "false"):
        return v.strip().lower() == "true"
    return None


def valid(o):
    if not isinstance(o, dict):
        return None
    out = {}
    for f in FIELDS:
        v = o.get(f)
        ok = as_bool(v.get("ok")) if isinstance(v, dict) else as_bool(v)
        if ok is None:
            return None
        out[f] = ok
    return out


def parse(text):
    text = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    s, e = text.find("{"), text.rfind("}")
    try:
        return json.loads(text[s:e + 1]) if 0 <= s < e else None
    except json.JSONDecodeError:
        return None


def hyp_of(row):
    t = row["texts"]
    t = json.loads(t) if isinstance(t, str) else t
    return re.sub(r"\s+", " ", "".join(x[1] for x in t).replace("</s>", " ")).strip()


suite = [json.loads(l) for l in open(SUITE, encoding="utf-8") if json.loads(l)["kind"] == "speech"]
sample = random.Random(20261202).sample(suite, min(N, len(suite)))
sample_ids = [c["cid"] for c in sample]
clip = {c["cid"]: c for c in sample}
jobs = []
cache = {}
for run in RUNS:
    rows = {json.loads(l)["cid"]: json.loads(l) for l in open(S / f"{run}.jsonl", encoding="utf-8")}
    cp = S / f"judge_{run}.jsonl"
    cache[run] = {json.loads(l)["cid"]: json.loads(l) for l in open(cp)} if cp.exists() else {}
    for cid in sample_ids:
        if cid not in cache[run] and cid in rows:
            jobs.append((run, cid, hyp_of(rows[cid])))
print(f"{len(jobs)} judge calls ({len(keys)} keys, {cap * len(keys)} parallel)", flush=True)
lock = threading.Lock()


def work(job):
    run, cid, hyp = job
    c = clip[cid]
    if not hyp:
        return run, cid, {f: False for f in FIELDS}, "empty output"
    for _ in range(2):                                   # one re-ask on invalid JSON, as run_eval
        try:
            v = valid(parse(chat(USER.format(src=c["src"], ref=c["ref"], hyp=hyp))))
        except RuntimeError:
            return run, cid, None, "outage"
        if v is not None:
            return run, cid, v, ""
    return run, cid, {f: False for f in FIELDS}, "judge reply invalid after re-ask"


done = 0
with ThreadPoolExecutor(max_workers=cap * len(keys)) as ex:
    for fut in as_completed([ex.submit(work, j) for j in jobs]):
        run, cid, fields, note = fut.result()
        done += 1
        if fields is None:                               # outage: not stored, retried next time
            continue
        rec = {"cid": cid, "fields": fields, "pass": all(fields.values()), "note": note}
        with lock:
            cache[run][cid] = rec
            with open(S / f"judge_{run}.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
        if done % 200 == 0:
            print(f"  {done}/{len(jobs)}", flush=True)
print(f"\nI1 intent pass rate on the same {len(sample_ids)} validation clips (text stream):")
common = [c for c in sample_ids if all(c in cache[r] for r in RUNS)]
for run in RUNS:
    recs = [cache[run][c] for c in common]
    pr = sum(r["pass"] for r in recs) / max(1, len(recs))
    fails = {f: round(1 - sum(r["fields"][f] for r in recs) / max(1, len(recs)), 3) for f in FIELDS}
    print(f"  {run:16s} pass {pr:.3f}  (n={len(recs)})  field fail rates {fails}")
print("JUDGE DONE")
