#!/usr/bin/env python3
"""
causal_offset.py - per-clip English start offset that restores causality after head trimming.

Why
---
part1 placed every English word j after a Hindi deadline
    r_j = hi_words[a_j - 1].end + 0.25 s        (a_j = deps arrival, running max over j)
and realised that lag as head silence + a few capped splices. The head therefore paid for
the lag of LATER words, not only the first one.

trim_head.py cut the head down to the FIRST word's need only (t0 of arrivals[0], clamped to
p95). Every later word whose lag was being paid by the head can now start before the Hindi
that predicts it. The "English shorter than Hindi" symptom is a side effect of this.

Fix, with no audio re-processing: at pair-building time, place the trimmed English at a
per-clip offset (leading silence frames) of

    shift = max(0, max_j (deadline_j - start_j))     rounded UP to 80 ms frames

where start_j comes from the MFA alignment of the head-trimmed audio and deadline_j uses
Hindi-side facts only (deps arrivals + Part A hi_words). shift is the smallest delay for
which no English word precedes its Hindi deadline, so it adds the least latency that the
fix allows.

Inputs (pinned)
---------------
  team2-2-59/sarvam-midterm-dataset @ SRC_REV : deps_silence_corrected.jsonl  (Hindi arrival
                                             indices only; no English timings are read)
  team2-2-59/sarvam-midterm-dataset @ PART_A_REV : manifest.jsonl  (hi_words)
  samplergugu/sarvam-checkpoint-ft-pairs   : mfa_alignments/part_*.jsonl (MFA on trimmed audio),
                                             trim_plan.jsonl

Output
------
  en_causal_plan.jsonl : one row per clip (default --out), fields
      id, file_name, status (ok | drop_long_pause | drop_long_tail | drop_no_hindi_deps |
      drop_no_alignment), policy {mode, lookahead, margin}, head_trimmed_s,
      head_frames, head_s, insertions [[cut_s_on_trimmed_clock, frames], ...], added_s,
      longest_pause_s, words_early_before, unmatched_tokens, en_first_start_s,
      en_last_end_s, hi_speech_end_s, tail_lag_s, duration_out_s, words_out
  words_out = MFA word times already shifted onto the output of apply_plan(); put these in
  the training-pair manifest. Never use the raw MFA times with the padded audio.
  (--compare prints the summary for lookahead 0/1/2 and writes nothing.)

Usage
-----
  set HF_TOKEN / HF_TOKEN_SRC / HF_TOKEN_PARTA, then
  python causal_offset.py --lookahead 1 --margin 0.24
  python causal_offset.py --compare             # summary for lookahead 0/1/2, writes nothing
  python causal_offset.py --selftest            # synthetic checks, no network
"""
from __future__ import annotations

import argparse
import difflib
import glob
import json
import math
import os
import re
import sys
import unicodedata

FRAME_S = 0.08
SRC_REPO, SRC_REV = "team2-2-59/sarvam-midterm-dataset", "790f4d34b0b22a5c30996c85b141548e42b55512"
DEPS_FILE = "deps_silence_corrected.jsonl"
PART_A_REPO, PART_A_REV = "team2-2-59/sarvam-midterm-dataset", "d2d8f9ed6157fc824a93c227bed1e1160d3a2896"
PART_A_MANIFEST = "manifest.jsonl"
PAIRS_REPO = "samplergugu/sarvam-checkpoint-ft-pairs"


# ---------------------------------------------------------------- MFA text normalisation
# Copied from mfa_align_kaggle.ipynb cell 5 so each en_text token maps to the MFA words it produced.
def _n(x, **kw):
    from num2words import num2words
    try:
        return num2words(x, **kw)
    except Exception:
        return " ".join(num2words(int(d)) for d in str(x) if d.isdigit())


def _time(m):
    h, mm = int(m.group(1)), int(m.group(2))
    if mm == 0:
        return f" {_n(h)} "
    return f" {_n(h)} {'oh ' + _n(mm) if mm < 10 else _n(mm)} "


def _number(m):
    s = m.group(0)
    if "." in s:
        a, b = s.split(".", 1)
        return f" {_n(int(a.replace(',', '') or 0))} point {' '.join(_n(int(d)) for d in b)} "
    if "," in s:
        return f" {_n(int(s.replace(',', '')))} "
    if len(s) == 4 and 1100 <= int(s) <= 2099:
        return f" {_n(int(s), to='year')} "
    if len(s) > 6 or (len(s) > 1 and s[0] == "0"):
        return " " + " ".join(_n(int(d)) for d in s) + " "
    return f" {_n(int(s))} "


def normalize(text):
    from unidecode import unidecode
    t = unidecode(unicodedata.normalize("NFKC", text))
    t = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: f" {_n(int(m.group(1)), to='ordinal')} ", t)
    t = re.sub(r"\b(\d{1,2}):(\d{2})\b", _time, t)
    t = re.sub(r"(\d)%", r"\1 percent", t)
    t = re.sub(r"([A-Za-z])(\d)", r"\1 \2", t)
    t = re.sub(r"(\d)([A-Za-z])", r"\1 \2", t)
    t = re.sub(r"\d+(?:,\d{3})*(?:\.\d+)?", _number, t)
    t = t.lower().replace("&", " and ").replace("+", " plus ").replace("$", " dollars ")
    t = re.sub(r"[-/_.]", " ", t)
    t = re.sub(r"[^a-z' ]+", " ", t)
    return " ".join(w.strip("'") for w in t.split() if w.strip("'"))


# ---------------------------------------------------------------- core
def token_starts(en_text: str, mfa_words: list[dict], norm=normalize) -> list[float | None]:
    """Start time (s, trimmed-audio clock) of each whitespace token of en_text.

    Each token is normalised on its own; the token's MFA words are matched to the MFA output
    by sequence alignment, so dropped or <unk> words only lose their own token.
    """
    toks = en_text.split()
    flat, owner = [], []
    for i, t in enumerate(toks):
        for w in norm(t).split():
            flat.append(w)
            owner.append(i)
    got = [w["word"].lower() for w in mfa_words]
    starts: list[float | None] = [None] * len(toks)
    sm = difflib.SequenceMatcher(a=flat, b=got, autojunk=False)
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            i = owner[blk.a + k]
            s = float(mfa_words[blk.b + k]["start"])
            if starts[i] is None or s < starts[i]:
                starts[i] = s
    return starts


def deadlines(arrivals: list, hi_ends: list[float], lookahead: int, margin: float) -> list[float]:
    """Hindi time before which English word j must not start.

    part1 stored a_j = min(n, cp_j + 2), where cp_j is the 1-based Hindi word at which word j's
    log-prob jumps. We recover cp_j = a_j - 2 and wait for word cp_j + lookahead to END.
    lookahead=2, margin=0.25 reproduces part1 exactly.
    """
    n = len(hi_ends)
    out, run = [], 0.0
    for a in arrivals:
        cp = max(1, int(a[0]) - 2)
        k = min(n, max(1, cp + lookahead))
        run = max(run, hi_ends[k - 1] + margin)       # running max: the schedule never rewinds
        out.append(run)
    return out


def clip_offset(en_text, mfa_words, arrivals, hi_ends, lookahead, margin, norm=normalize):
    starts = token_starts(en_text, mfa_words, norm)
    m = len(starts)
    if len(arrivals) != m:
        # deps were built over a different tokenisation: map by relative position
        arrivals = [arrivals[min(len(arrivals) - 1, round(j * len(arrivals) / max(m, 1)))]
                    for j in range(m)]
        mapped = "positional"
    else:
        mapped = "exact"
    dl = deadlines(arrivals, hi_ends, lookahead, margin)
    worst, arg, early = 0.0, -1, 0
    for j, (s, d) in enumerate(zip(starts, dl)):
        if s is None:
            continue
        if d - s > 0:
            early += 1
        if d - s > worst:
            worst, arg = d - s, j
    frames = math.ceil(worst / FRAME_S - 1e-9) if worst > 0 else 0
    return {
        "offset_frames": frames,
        "offset_s": round(frames * FRAME_S, 3),
        "words_early_before": early,
        "max_deficit_s": round(worst, 3),
        "binding_word": arg,
        "unmatched_tokens": sum(s is None for s in starts),
        "arrival_map": mapped,
    }


# ---------------------------------------------------------------- mode "splice": minimal causal pauses
def token_spans(en_text, mfa_words, norm=normalize):
    """(first_mfa_idx, last_mfa_idx) per en_text token, None when unmatched."""
    toks = en_text.split()
    flat, owner = [], []
    for i, t in enumerate(toks):
        for w in norm(t).split():
            flat.append(w)
            owner.append(i)
    got = [w["word"].lower() for w in mfa_words]
    spans = [None] * len(toks)
    for blk in difflib.SequenceMatcher(a=flat, b=got, autojunk=False).get_matching_blocks():
        for k in range(blk.size):
            i, b = owner[blk.a + k], blk.b + k
            spans[i] = (b, b) if spans[i] is None else (min(spans[i][0], b), max(spans[i][1], b))
    return spans


def splice_plan(en_text, mfa_words, arrivals, hi_ends, lookahead, margin, gap_min=0.02,
                norm=normalize):
    """Smallest per-word delay that makes every English token causal, realised as silence
    inserted only at real inter-word gaps (MFA) of the trimmed audio, else at the head.

    Returns head_frames and insertions [[cut_s, frames], ...] on the trimmed-audio clock.
    Every token j is delayed by exactly the frames inserted at or before it, which is
    >= ceil(deficit_j); a pause that cannot sit at token j's own boundary is moved to the
    latest earlier gap (earlier = more delay, never less).
    """
    spans = token_spans(en_text, mfa_words, norm)
    m = len(spans)
    if len(arrivals) != m:
        arrivals = [arrivals[min(len(arrivals) - 1, round(j * len(arrivals) / max(m, 1)))]
                    for j in range(m)]
    dl = deadlines(arrivals, hi_ends, lookahead, margin)

    need, run = [], 0
    for j, sp in enumerate(spans):
        if sp is not None:
            d = dl[j] - float(mfa_words[sp[0]]["start"])
            run = max(run, math.ceil(d / FRAME_S - 1e-9) if d > 0 else 0)
        need.append(run)                       # nondecreasing frames of delay for token j

    # usable cut before token j: real silence between previous token's last word and j's first
    cut = {}
    prev_end = None
    for j, sp in enumerate(spans):
        if sp is None:
            continue
        s = float(mfa_words[sp[0]]["start"])
        if prev_end is not None and s - prev_end >= gap_min:
            cut[j] = round((prev_end + s) / 2, 3)
        prev_end = float(mfa_words[sp[1]]["end"])

    ins = {}                                   # boundary token index (0 = head) -> frames
    have = 0
    good = [0]
    for j in range(m):
        if j in cut:
            good.append(j)
        if need[j] > have:
            b = good[-1]                       # latest usable boundary <= j
            ins[b] = ins.get(b, 0) + need[j] - have
            have = need[j]
    head = ins.pop(0, 0)
    early = sum(1 for j, sp in enumerate(spans)
                if sp is not None and dl[j] - float(mfa_words[sp[0]]["start"]) > 0)
    return {"head_frames": head, "head_s": round(head * FRAME_S, 3),
            "insertions": [[cut[b], f] for b, f in sorted(ins.items())],
            "added_s": round((head + sum(ins.values())) * FRAME_S, 3),
            "words_early_before": early, "delay_frames": need,
            "unmatched_tokens": sum(sp is None for sp in spans)}


def apply_plan(y, sr, plan, fill=None):
    """Insert the plan's silence into a 1-D numpy waveform (trimmed audio). fill(n) -> samples.

    v2 optional keys (absent = old behaviour, bit-identical): ``tail_frames`` (trailing silence
    appended after the audio) and ``fade_ms`` (linear fade-out / fade-in of that many ms on the
    speech on both sides of every mid-utterance insertion, so cuts do not click)."""
    import numpy as np
    fill = fill or (lambda n: np.zeros(n, dtype=y.dtype))
    fr = int(round(FRAME_S * sr))
    fade = int(round(float(plan.get("fade_ms", 0) or 0) * sr / 1000))
    y = np.array(y, copy=True) if fade else y
    parts, last = [fill(plan["head_frames"] * fr)], 0
    for t, f in plan["insertions"]:
        c = int(round(t * sr))
        if fade:
            a = min(fade, c - last)
            if a > 0:
                y[c - a:c] *= np.linspace(1.0, 0.0, a, dtype=y.dtype)
            b = min(fade, len(y) - c)
            if b > 0:
                y[c:c + b] *= np.linspace(0.0, 1.0, b, dtype=y.dtype)
        parts += [y[last:c], fill(f * fr)]
        last = c
    parts.append(y[last:])
    tail = int(plan.get("tail_frames", 0) or 0)
    if tail:
        parts.append(fill(tail * fr))
    return np.concatenate(parts)


def shift_words(words, plan):
    """MFA word times on the trimmed clock -> times on the output of apply_plan."""
    out = []
    for w in words:
        sh = plan["head_frames"] + sum(f for t, f in plan["insertions"] if t <= float(w["start"]))
        out.append({**w, "start": round(float(w["start"]) + sh * FRAME_S, 3),
                    "end": round(float(w["end"]) + sh * FRAME_S, 3)})
    return out


# ---------------------------------------------------------------- IO
def jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def fetch(work):
    from huggingface_hub import hf_hub_download, snapshot_download
    tok = os.environ.get("HF_TOKEN")
    tok_src = os.environ.get("HF_TOKEN_SRC", tok)
    tok_a = os.environ.get("HF_TOKEN_PARTA", tok)
    deps = hf_hub_download(SRC_REPO, DEPS_FILE, repo_type="dataset", revision=SRC_REV,
                           token=tok_src, local_dir=work)
    man = hf_hub_download(PART_A_REPO, PART_A_MANIFEST, repo_type="dataset", revision=PART_A_REV,
                          token=tok_a, local_dir=work)
    d = snapshot_download(PAIRS_REPO, repo_type="dataset", token=tok, local_dir=work + "/pairs",
                          allow_patterns=["mfa_alignments/*.jsonl", "trim_plan.jsonl"])
    return deps, man, sorted(glob.glob(d + "/mfa_alignments/*.jsonl")), d + "/trim_plan.jsonl"


def run(args, lookahead, margin, write):
    deps_p, man_p, align_ps, plan_p = fetch(args.work)
    arr = {r["id"]: r["arrivals"] for r in jsonl(deps_p)}
    hi = {}
    for r in jsonl(man_p):
        hw = r.get("hi_words") or []
        if hw:
            hi[r["id"]] = [float(w["end"]) for w in hw]
    plan = {r["id"]: r for r in jsonl(plan_p)}

    rows = []
    for p in align_ps:
        for a in jsonl(p):
            rid = a["id"]
            words = a.get("words") or a.get("mfa_word_level_timestamps") or []
            status = a.get("status") or a.get("mfa_status")
            row = {"id": rid, "file_name": a.get("file_name"),
                   "head_trimmed_s": round(float(plan.get(rid, {}).get("trim", 0.0) or 0.0), 3),
                   "policy": {"mode": "splice", "lookahead": lookahead, "margin": margin}}
            if rid not in arr or rid not in hi:
                row["status"] = "drop_no_hindi_deps"
            elif status != "aligned" or not words:
                row["status"] = "drop_no_alignment"
            else:
                pl = splice_plan(a["en_text"], words, arr[rid], hi[rid], lookahead, margin)
                sw = shift_words(words, pl)
                longest = max([f for _, f in pl["insertions"]] + [pl["head_frames"]]) * FRAME_S
                row.update({k: pl[k] for k in ("head_frames", "head_s", "insertions", "added_s",
                                               "words_early_before", "unmatched_tokens")})
                row["longest_pause_s"] = round(longest, 3)
                row["en_first_start_s"] = sw[0]["start"]
                row["en_last_end_s"] = sw[-1]["end"]
                row["hi_speech_end_s"] = round(hi[rid][-1], 3)
                row["tail_lag_s"] = round(sw[-1]["end"] - hi[rid][-1], 3)
                row["duration_out_s"] = round(float(a.get("duration") or 0) + pl["added_s"], 3)
                row["words_out"] = sw          # ship these in the training-pair manifest
                if longest > args.max_pause:
                    row["status"] = "drop_long_pause"
                elif row["tail_lag_s"] > args.max_tail:
                    row["status"] = "drop_long_tail"
                else:
                    row["status"] = "ok"
            rows.append(row)

    summarize(rows, lookahead, margin)
    if write:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
        print("wrote", args.out, len(rows), "rows")
    return rows


def _pct(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def summarize(rows, lookahead, margin):
    from collections import Counter
    print(f"\n=== splice | lookahead={lookahead} margin={margin}s | clips {len(rows)} ===")
    print("status:", dict(Counter(r["status"] for r in rows)))
    al = [r for r in rows if "head_frames" in r]
    ok = [r for r in rows if r["status"] == "ok"]
    if not al:
        return
    print(f"clips with >=1 early word as trimmed: {sum(r['words_early_before'] > 0 for r in al)}"
          f" ({100 * sum(r['words_early_before'] > 0 for r in al) / len(al):.1f}%)")
    for name, key in (("first word s", "en_first_start_s"), ("head s", "head_s"),
                      ("added s", "added_s"), ("longest pause", "longest_pause_s"),
                      ("tail lag s", "tail_lag_s")):
        xs = [r[key] for r in ok]
        print("  %-14s mean %5.2f p50 %5.2f p90 %5.2f p99 %5.2f" % (
            name, sum(xs) / len(xs), _pct(xs, .5), _pct(xs, .9), _pct(xs, .99)))
    print("  pauses/clip    mean %.2f" % (sum(len(r["insertions"]) for r in ok) / len(ok)))
    print(f"  tokens unmatched to MFA: {sum(r['unmatched_tokens'] for r in al)}")
    print(f"  kept hours (English out): {sum(r['duration_out_s'] for r in ok) / 3600:.1f}")


# ---------------------------------------------------------------- self-test
def selftest():
    simple = lambda t: re.sub(r"[^a-z' ]+", " ", t.lower()).strip()
    hi_ends = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]                       # 6 Hindi words
    arrivals = [[3, 0, 3], [4, 0, 4], [8, 0, 6]]                   # a_j (cp+2), clipped to n
    # lookahead 2 margin .25 => deadlines: hw[2]=1.5+.25, hw[3]=2.0+.25, hw[5]=3.0+.25
    dl = deadlines(arrivals, hi_ends, 2, 0.25)
    assert dl == [1.75, 2.25, 3.25], dl
    # lookahead 0 => cp words: 1, 2, 6 => 0.75, 1.25, 3.25
    assert deadlines(arrivals, hi_ends, 0, 0.25) == [0.75, 1.25, 3.25]
    # English "hello big world": first word fine, last word 0.95 s early
    mfa = [{"word": "hello", "start": 1.8, "end": 2.1}, {"word": "big", "start": 2.3, "end": 2.5},
           {"word": "world", "start": 2.3 + 0.0, "end": 2.9}]
    r = clip_offset("Hello, big world.", mfa, arrivals, hi_ends, 2, 0.25, norm=simple)
    assert r["words_early_before"] == 1 and r["binding_word"] == 2, r
    assert r["offset_frames"] == math.ceil(0.95 / 0.08) == 12, r
    # after the offset nothing is early
    sh = [{**w, "start": w["start"] + r["offset_s"]} for w in mfa]
    assert clip_offset("Hello, big world.", sh, arrivals, hi_ends, 2, 0.25, norm=simple)["offset_frames"] == 0
    # dropped MFA word only loses its own token
    r2 = clip_offset("Hello, big world.", [mfa[0], mfa[2]], arrivals, hi_ends, 2, 0.25, norm=simple)
    assert r2["unmatched_tokens"] == 1 and r2["offset_frames"] == 12, r2
    # multi-word normalisation: "25" -> "twenty five" maps to one token
    n2 = lambda t: "twenty five" if t == "25" else simple(t)
    st = token_starts("pay 25 now", [{"word": "pay", "start": 0, "end": .2},
                                     {"word": "twenty", "start": .3, "end": .5},
                                     {"word": "five", "start": .5, "end": .7},
                                     {"word": "now", "start": .8, "end": 1}], norm=n2)
    assert st == [0, .3, .8], st
    # tokenisation mismatch -> positional map, still returns an offset
    r3 = clip_offset("Hello big world again", mfa + [{"word": "again", "start": 3.0, "end": 3.3}],
                     arrivals, hi_ends, 2, 0.25, norm=simple)
    assert r3["arrival_map"] == "positional"
    # splice mode: words 0,1 fine; word 2 needs 0.95 s and has a 0.2 s gap before it -> pause there
    mg = [mfa[0], mfa[1], {"word": "world", "start": 2.7, "end": 3.0}]    # 0.2 s gap, needs 0.55 s
    p = splice_plan("Hello, big world.", mg, arrivals, hi_ends, 2, 0.25, norm=simple)
    assert p["head_frames"] == 0 and p["insertions"] == [[2.6, 7]], p
    w2 = shift_words(mg, p)
    assert w2[0]["start"] == 1.8 and abs(w2[2]["start"] - (2.7 + 0.56)) < 1e-6, w2
    # no gap before word 2 -> moves to the latest earlier gap (none) -> head
    tight = [mfa[0], {"word": "big", "start": 2.1, "end": 2.3}, {"word": "world", "start": 2.3, "end": 2.9}]
    p2 = splice_plan("Hello, big world.", tight, arrivals, hi_ends, 2, 0.25, norm=simple)
    assert p2["head_frames"] == 12 and p2["insertions"] == [], p2
    import numpy as np
    y = np.ones(24000 * 3, dtype=np.int16)
    assert len(apply_plan(y, 24000, p)) == len(y) + 7 * 1920
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lookahead", type=int, default=1,
                    help="Hindi words after the predictability change point to wait for (part1 used 2)")
    ap.add_argument("--margin", type=float, default=0.24, help="seconds after that word ends (part1: 0.25)")
    ap.add_argument("--work", default="causal_offset_work")
    ap.add_argument("--out", default="en_causal_plan.jsonl")
    ap.add_argument("--max-pause", type=float, default=5.0, help="drop clips needing a longer single pause (s)")
    ap.add_argument("--max-tail", type=float, default=6.0, help="drop clips ending this long after the Hindi (s)")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    os.makedirs(a.work, exist_ok=True)
    if a.compare:
        for la in (0, 1, 2):
            run(a, la, a.margin, write=False)
        return
    run(a, a.lookahead, a.margin, write=True)


if __name__ == "__main__":
    sys.exit(main())
