"""v9 silence plan for the English target (pure functions, no I/O).

What it fixes (measured on v7's en_causal_plan.jsonl, see V9_PLAN.md):
  * deadlines: an English word may start only after the LAST Hindi word its content links to
    (word aligner) has ended, + ``lookahead`` more Hindi words + ``margin`` seconds. Only CONTENT
    words set deadlines; function words ("the", "of", ...) inherit, because their links are
    unreliable (repeated Hindi words). The deadline never rewinds (running max).
  * placement: the delay a word needs is filled backwards over earlier gaps with a cap on the
    TOTAL pause (natural gap + inserted): sentence/punctuation gaps first (natural pause spots),
    then mid-phrase gaps (small), then an optional longer hold at the latest sentence boundary,
    and only then the head. No mid-sentence holes.
  * tail: trailing silence so the target audio (and so the text EOS) ends just after the Hindi
    clip ends, without moving any word.
  * fades on every insertion (apply_plan fade_ms).
Times: English token times on the head-trimmed clock (the WAV the plan is applied to), Hindi
times on the Hindi clip clock; both streams start at t = 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

FRAME_S = 0.08
SENT_END = (".", "?", "!", "।")
PUNCT = (",", ";", ":")
STOPWORDS = frozenset("""
a an the of to in on at by for from with as and or but if so than that this these those it its
is are was were be been being am do does did has have had will would shall should can could may might
must not no yes i you he she we they me him her us them my your his our their mine yours what which
who whom whose when where why how there here then also just very too more most such into onto over
under about after before up down out off again only own same both each few other some any all nor
""".split())


@dataclass(frozen=True)
class Policy:
    name: str
    lookahead: int            # Hindi words to wait after the linked word (Exact 0, Tight 1, Safe 2)
    margin_s: float           # extra seconds after that word ends
    cap_mid_s: float = 0.3    # max TOTAL pause at a mid-phrase gap
    cap_punct_s: float = 0.9  # max TOTAL pause at a comma/semicolon gap
    cap_sent_s: float = 0.9   # max TOTAL pause at a sentence boundary
    sent_hold_s: float = 0.0  # extra hold allowed at the latest sentence boundary before the head
    punct_hold_s: float = 0.0  # extra hold allowed at comma/semicolon boundaries (after sentence holds)
    head_budget_s: float = 0.0  # overflow goes to the START first, up to this; only the rest to holds
    tail_s: float = 0.2       # audio must end >= Hindi clip end + tail_s
    fade_ms: float = 5.0
    gap_min_s: float = 0.02   # only real gaps can take silence
    max_head_s: float = 8.0   # beyond this the pair is mis-aligned: drop
    source_tail_cap_s: float | None = None  # trim Hindi audio to last word end + this (plan.source_end_s)


def norm_token(t: str) -> str:
    return "".join(ch for ch in t.lower() if ch.isalnum() or ch == "'").strip("'")


def deadlines(tokens: Sequence[str], links: Sequence[Sequence[int]], hi_ends: Sequence[float],
              lookahead: int, margin_s: float) -> list[float]:
    """Earliest start (s, Hindi clock) per English token; non-decreasing."""
    n = len(hi_ends)
    run, out = 0, []
    for tok, lk in zip(tokens, links):
        if lk and norm_token(tok) not in STOPWORDS:
            run = max(run, max(lk))
        k = min(n - 1, run + lookahead)
        out.append(hi_ends[k] + margin_s)
    for i in range(1, len(out)):            # never rewind
        out[i] = max(out[i], out[i - 1])
    return out


def gap_kind(prev_token: str) -> str:
    t = prev_token.rstrip("\"')]")
    if t.endswith(SENT_END):
        return "sent"
    if t.endswith(PUNCT):
        return "punct"
    return "mid"


def build_plan(tokens: Sequence[str], starts: Sequence[float], ends: Sequence[float],
               links: Sequence[Sequence[int]], hi_ends: Sequence[float], hi_clip_s: float,
               en_audio_s: float, pol: Policy) -> dict:
    """Plan for one pair. Returns head/insertions/tail (frames), shifted token times, stats."""
    m = len(tokens)
    if not (m == len(starts) == len(ends) == len(links)) or m == 0:
        return {"status": "drop_bad_input"}
    if not any(lk for lk in links):
        return {"status": "drop_no_links"}
    source_end = None
    if pol.source_tail_cap_s is not None and hi_ends:
        # Long trailing Hindi silence: the Hindi clip (and so the target tail and both EOS) is cut
        # at last word end + cap; the trainer trims the source WAV to plan.source_end_s.
        limit = round(max(hi_ends) + pol.source_tail_cap_s, 3)
        if hi_clip_s > limit:
            hi_clip_s = source_end = limit
    dl = deadlines(tokens, links, hi_ends, pol.lookahead, pol.margin_s)
    need, run = [], 0
    for j in range(m):
        d = dl[j] - starts[j]
        run = max(run, math.ceil(d / FRAME_S - 1e-9) if d > 0 else 0)
        need.append(run)

    cap = {"mid": pol.cap_mid_s, "punct": pol.cap_punct_s, "sent": pol.cap_sent_s}
    natural = [0.0] * m
    kind = ["head"] + [gap_kind(tokens[j - 1]) for j in range(1, m)]
    usable = [False] * m
    room = [0] * m
    for j in range(1, m):
        natural[j] = max(0.0, starts[j] - ends[j - 1])
        usable[j] = natural[j] >= pol.gap_min_s
        room[j] = max(0, math.floor((cap[kind[j]] - natural[j]) / FRAME_S + 1e-9)) if usable[j] else 0
    hold_room = [math.floor(pol.sent_hold_s / FRAME_S + 1e-9) if (usable[j] and kind[j] == "sent") else 0
                 for j in range(m)]
    punct_hold = [math.floor(pol.punct_hold_s / FRAME_S + 1e-9) if (usable[j] and kind[j] == "punct") else 0
                  for j in range(m)]
    fill = [0] * m
    head = 0
    have = 0
    for j in range(m):
        deficit = need[j] - have
        if deficit <= 0:
            continue
        for tier in (("sent", "punct"), ("mid",)):          # natural pause spots first, latest first
            for g in range(j, 0, -1):
                if deficit <= 0:
                    break
                if kind[g] in tier and room[g] > 0:
                    add = min(deficit, room[g])
                    fill[g] += add
                    room[g] -= add
                    deficit -= add
        budget = math.floor(pol.head_budget_s / FRAME_S + 1e-9)
        if deficit > 0 and head < budget:                    # start budget: a normal-length start first
            add = min(deficit, budget - head)
            head += add
            deficit -= add
        if deficit > 0:                                      # optional longer hold at a sentence end
            for g in range(j, 0, -1):
                if deficit <= 0:
                    break
                if hold_room[g] > 0:
                    add = min(deficit, hold_room[g])
                    fill[g] += add
                    hold_room[g] -= add
                    deficit -= add
        if deficit > 0:                                      # then a longer hold at a clause (comma)
            for g in range(j, 0, -1):
                if deficit <= 0:
                    break
                if punct_hold[g] > 0:
                    add = min(deficit, punct_hold[g])
                    fill[g] += add
                    punct_hold[g] -= add
                    deficit -= add
        if deficit > 0:
            head += deficit
        have = need[j]
    if head * FRAME_S > pol.max_head_s:
        return {"status": "drop_long_head", "head_s": round(head * FRAME_S, 3)}

    shift, acc = [], head
    for j in range(m):
        acc += fill[j]
        shift.append(acc)
    added = head + sum(fill)
    audio_out = en_audio_s + added * FRAME_S
    tail = max(0, math.ceil((hi_clip_s + pol.tail_s - audio_out) / FRAME_S - 1e-9))
    insertions = [[round((ends[g - 1] + starts[g]) / 2, 3), fill[g]] for g in range(1, m) if fill[g] > 0]
    words = [{"word": tokens[j], "start": round(starts[j] + shift[j] * FRAME_S, 3),
              "end": round(ends[j] + shift[j] * FRAME_S, 3)} for j in range(m)]
    out_gaps = [words[j]["start"] - words[j - 1]["end"] for j in range(1, m)]
    early = sum(1 for j in range(m) if words[j]["start"] < dl[j] - 1e-6)
    plan = {"head_frames": head, "insertions": insertions, "tail_frames": tail, "fade_ms": pol.fade_ms}
    if source_end is not None:
        plan["source_end_s"] = source_end
    return {
        "status": "ok",
        "plan": {**plan,
                 "policy": {"name": pol.name, "lookahead": pol.lookahead, "margin_s": pol.margin_s,
                            "cap_mid_s": pol.cap_mid_s, "cap_punct_s": pol.cap_punct_s,
                            "cap_sent_s": pol.cap_sent_s, "sent_hold_s": pol.sent_hold_s,
                            "punct_hold_s": pol.punct_hold_s, "head_budget_s": pol.head_budget_s,
                            "source_tail_cap_s": pol.source_tail_cap_s,
                            "tail_s": pol.tail_s, "deadlines": "aligner content-word links, running max"}},
        "words": words,
        "duration_out": round(audio_out + tail * FRAME_S, 3),
        "stats": {"head_s": round(head * FRAME_S, 3), "added_s": round(added * FRAME_S, 3),
                  "tail_s": round(tail * FRAME_S, 3), "early_tokens": early,
                  "longest_pause_s": round(max(out_gaps, default=0.0), 3),
                  "pauses_over_1s": sum(g > 1.0 for g in out_gaps),
                  "first_word_s": words[0]["start"], "last_word_end_s": words[-1]["end"],
                  "source_trimmed": source_end is not None},
    }


_OPENERS = ("(", "[", "{", "“", "‘", "₹", "$", "#")


def merge_punct_tokens(tokens: Sequence[str], starts: Sequence[float], ends: Sequence[float],
                       links: Sequence[Sequence[int]]) -> tuple[list[str], list[float], list[float],
                                                                list[list[int]]]:
    """Merge punctuation-only tokens (",", "-", "...", '"') into a neighbour word, so no
    frame carries punctuation alone. Closing punctuation joins the previous word, an opening
    bracket/quote (or a leading token) joins the next. Times span both; links are united.
    The target text must then be rebuilt as " ".join(tokens) (whitespace words == tokens)."""
    out_t: list[str] = []
    out_s: list[float] = []
    out_e: list[float] = []
    out_l: list[list[int]] = []
    pending: list[tuple[str, float, list[int]]] = []     # openers waiting for the next word
    for tok, s, e, lk in zip(tokens, starts, ends, links):
        if norm_token(tok):
            text = "".join(p for p, _, _ in pending) + tok
            start = min([s] + [p_s for _, p_s, _ in pending])
            lks = list(lk) + [i for _, _, p_l in pending for i in p_l]
            pending = []
            out_t.append(text)
            out_s.append(start)
            out_e.append(e)
            out_l.append(sorted(set(lks)))
        elif out_t and not tok.startswith(_OPENERS):
            out_t[-1] += tok
            out_e[-1] = max(out_e[-1], e)
            out_l[-1] = sorted(set(out_l[-1]) | set(lk))
        else:
            pending.append((tok, s, list(lk)))
    if pending:                                         # trailing openers: attach to the last word
        if out_t:
            out_t[-1] += "".join(p for p, _, _ in pending)
            out_e[-1] = max(out_e[-1], max(ends[-len(pending):]))
        else:                                           # nothing but punctuation: leave unchanged
            return list(tokens), list(starts), list(ends), [list(x) for x in links]
    return out_t, out_s, out_e, out_l


def unshift_tokens(words: Sequence[dict], plan: dict) -> tuple[list[float], list[float]]:
    """Token times on the padded clock of an OLD plan -> head-trimmed clock (inverse of shift_words)."""
    head = int(plan.get("head_frames", 0))
    cuts = sorted((float(c), int(f)) for c, f in plan.get("insertions", []))

    def back(x: float) -> float:
        shift = head
        for c, f in cuts:
            if x - (shift + f) * FRAME_S >= c - 1e-6:
                shift += f
            else:
                break
        return x - shift * FRAME_S

    starts = [back(float(w["start"])) for w in words]
    ends = [s + (float(w["end"]) - float(w["start"])) for s, w in zip(starts, words)]
    return starts, ends


POLICIES = {
    "exact": Policy("exact", lookahead=0, margin_s=0.25),
    "tight": Policy("tight", lookahead=1, margin_s=0.25),
    "safe": Policy("safe", lookahead=2, margin_s=0.40),
}
# v9 final (user decision 2026-12-01): Tight + start budget 4 s + sentence hold 3 s + comma hold 3 s
# (the tightB trial plan) + trailing Hindi silence capped at 1 s.
POLICIES["v9"] = Policy("tight_budget4_sent3_comma3_src1", lookahead=1, margin_s=0.25, sent_hold_s=3.0,
                        punct_hold_s=3.0, head_budget_s=4.0, source_tail_cap_s=1.0)
