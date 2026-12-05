"""Filter a §5.2 manifest down to records that pass every Part A / §5.2 rule.

Mirrors scripts/validate_part_a.py (which crashes on None en_text) but collects
failures by reason instead of aborting, and writes a cleaned manifest.
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

import soundfile as sf

SENTENCE_FINAL = ("।", "?", "!", ".", "॥")
_DIGIT = re.compile(r"[0-9०-९]")
_LATIN = re.compile(r"[A-Za-z]")
MAX_CLIP_S = 60.0

src_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("manifest.clean.jsonl")

lines = [l.strip() for l in (src_dir / "manifest.jsonl").read_text(encoding="utf-8").split("\n") if l.strip()]
print(f"input records: {len(lines)}")

kept, dropped = [], collections.Counter()


def check(rec):
    rid = rec.get("id", "?")
    for k in ("id", "audio", "duration", "source", "sentences", "hi_words", "translation_method"):
        if k not in rec:
            return f"missing field {k}"
    src = rec.get("source") or {}
    for k in ("corpus", "source_file", "start", "end", "synthetic"):
        if k not in src or src[k] in (None, ""):
            if not (k in ("start", "synthetic") and src.get(k) in (0, 0.0, False)):
                return f"source.{k} empty"
    if src.get("synthetic") and (not src.get("model") or not src.get("voice")):
        return "synthetic without model/voice"

    ap = src_dir / rec.get("audio", "")
    if not ap.exists():
        return "audio missing"
    info = sf.info(str(ap))
    if info.channels != 1:
        return "not mono"
    if info.samplerate != 24000:
        return "not 24 kHz"
    if info.subtype != "PCM_16":
        return "not PCM_16"
    dur = info.frames / info.samplerate
    if dur > MAX_CLIP_S:
        return "over 60 s"
    if abs(dur - float(rec.get("duration") or 0)) > 0.05:
        return "duration mismatch"

    sentences = rec.get("sentences") or []
    if not sentences:
        return "no sentences"
    for s in sentences:
        t = (s.get("hi_text") or "").strip()
        if not t:
            return "empty hi_text"
        if not t.endswith(SENTENCE_FINAL):
            return "hi_text missing final punctuation"
        if _DIGIT.search(t):
            return "hi_text has digits"
        if _LATIN.search(t):
            return "hi_text has Latin"
        if s.get("hi_start") is None or s.get("hi_end") is None:
            return "sentence timings missing"
        if not (s.get("en_text") or "").strip():
            return "empty en_text"

    words = rec.get("hi_words") or []
    if not words:
        return "no hi_words"
    last_start, last_end = -1.0, 0.0
    for w in words:
        ws = w.get("w", "")
        if _DIGIT.search(ws):
            return "word has digits"
        if _LATIN.search(ws):
            return "word has Latin"
        st, en = w.get("start", 0.0), w.get("end", 0.0)
        if st < 0 or en < st or st < last_start - 1e-6:
            return "word times unordered"
        if st < last_end - 0.05:
            return "word overlap"
        last_start, last_end = st, en
    return None


for line in lines:
    try:
        rec = json.loads(line)
    except Exception:
        dropped["invalid json"] += 1
        continue
    why = check(rec)
    if why:
        dropped[why] += 1
    else:
        kept.append(rec)

total_h = sum(float(r.get("duration") or 0) for r in kept) / 3600
with out_path.open("w", encoding="utf-8") as f:
    for r in kept:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"kept {len(kept)} | {total_h:.2f} h | dropped {sum(dropped.values())}")
for k, v in dropped.most_common():
    print(f"  {v:6d}  {k}")
