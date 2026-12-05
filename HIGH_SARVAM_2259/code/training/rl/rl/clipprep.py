"""Per-clip reward precompute (SPEC section 4a). Pure functions, no I/O, no GPU.

Times are on the Hindi clip clock (t = 0 at the start of the Part A clip). A noise prepend of p s
shifts every Hindi time (and every derived time: unit ends, checkpoints, deadlines) by +p; use
shift_clip() at rollout time so the stored prep stays prepend-free.
"""
from __future__ import annotations

import re
from typing import Sequence

from .textnorm import canonicalize_numbers, norm

GAP_S = 0.35
MIN_UNIT_WORDS = 4
MAX_UNIT_WORDS = 15
CHECKPOINT_LAG_S = 1.0
DEADLINE_LOOKAHEAD = 1
DEADLINE_MARGIN_S = 0.25

HI_CONJ = {"और", "लेकिन", "पर", "क्योंकि", "तो", "कि", "जो"}           # boundary BEFORE the word
HI_AUX = {"है", "हैं", "था", "थी", "थे", "गया", "गई", "दिया", "लिया"}  # boundary AFTER the word
_HI_PUNCT = re.compile(r"[\s।॥.,!?;:\"'()\[\]{}\-–—…]+")


def hi_norm(w: str) -> str:
    return _HI_PUNCT.sub("", w or "")


# ----------------------------------------------------------------------------- pause units
def _split_long(idx: list[int], words: Sequence[str]) -> list[list[int]]:
    if len(idx) <= MAX_UNIT_WORDS:
        return [idx]
    best = None
    for j in range(1, min(MAX_UNIT_WORDS, len(idx) - 1) + 1):   # unit = idx[:j], rest = idx[j:]
        w = hi_norm(words[idx[j]]) if j < len(idx) else ""
        prev = hi_norm(words[idx[j - 1]])
        if (w in HI_CONJ or prev in HI_AUX) and j >= MIN_UNIT_WORDS:
            best = j
    if best is None:
        best = len(idx) // 2
    return _split_long(idx[:best], words) + _split_long(idx[best:], words)


def pause_units(hi_words: Sequence[dict]) -> list[list[int]]:
    """Word-index lists. Gap split (>= 0.35 s), merge short (< 4 words) units into the previous one
    (the next one for the first), then split units > 15 words at the last clause boundary before
    word 15 (conjunction: split before it; finite auxiliary: split after it), else at the middle."""
    n = len(hi_words)
    if n == 0:
        return []
    units, cur = [], [0]
    for i in range(1, n):
        if float(hi_words[i]["start"]) - float(hi_words[i - 1]["end"]) >= GAP_S:
            units.append(cur)
            cur = []
        cur.append(i)
    units.append(cur)
    merged: list[list[int]] = []
    for u in units:
        if merged and len(u) < MIN_UNIT_WORDS:
            merged[-1] = merged[-1] + u
        else:
            merged.append(u)
    if len(merged) > 1 and len(merged[0]) < MIN_UNIT_WORDS:
        merged[1] = merged[0] + merged[1]
        merged.pop(0)
    words = [w["w"] for w in hi_words]
    out: list[list[int]] = []
    for u in merged:
        out += _split_long(u, words)
    return out


def checkpoints(hi_words: Sequence[dict], units: list[list[int]]) -> list[float]:
    """tau_k = end of unit k + 1.0 s (the final checkpoint, at rollout end, is added at reward time)."""
    return [float(hi_words[u[-1]]["end"]) + CHECKPOINT_LAG_S for u in units]


# ----------------------------------------------------------------------------- Hindi negation
HI_NEG = {"नहीं", "नही", "नहिं", "न", "ना", "मत", "नो"}
_TAG_NA_PREV = {"है", "हैं", "हो", "था", "थी", "थे", "करो", "चलो", "देखो", "सुनो", "बताओ", "आओ", "जाओ"}


def hindi_negation_flags(words: Sequence[str]) -> list[bool]:
    """Per word: is it a counted negation? Exclusions (count_negations.py rules): tag ना
    (utterance-final or after a copula / imperative: 'है ना', 'चलो ना'), 'क्यों न', 'नहीं तो'
    (otherwise), 'न केवल' (not only), 'यू नो' (you know)."""
    w = [hi_norm(x) for x in words]
    flags = []
    for i, x in enumerate(w):
        prev = w[i - 1] if i > 0 else ""
        nxt = w[i + 1] if i + 1 < len(w) else ""
        ok = x in HI_NEG
        if ok and x == "ना" and (nxt == "" or prev in _TAG_NA_PREV):
            ok = False
        if ok and x in ("न", "ना") and prev == "क्यों":
            ok = False
        if ok and x in ("नहीं", "नही") and nxt == "तो":
            ok = False
        if ok and x == "न" and nxt == "केवल":
            ok = False
        if ok and x == "नो" and prev == "यू":
            ok = False
        flags.append(ok)
    return flags


def unit_negations(hi_words: Sequence[dict], units: list[list[int]]) -> list[int]:
    flags = hindi_negation_flags([x["w"] for x in hi_words])
    return [sum(flags[i] for i in u) for u in units]


# ----------------------------------------------------------------------------- deadlines
def deadlines(tokens: Sequence[str], links: Sequence[Sequence[int]], hi_words: Sequence[dict]) -> list[float]:
    """silence_v2.deadlines(lookahead=1, margin 0.25 s): earliest start of each en_text token."""
    from silence_v2 import deadlines as v2_deadlines   # vendor/ on sys.path
    if len(tokens) != len(links):
        raise ValueError(f"{len(tokens)} tokens but {len(links)} link lists")
    hi_ends = [float(w["end"]) for w in hi_words]
    return v2_deadlines(tokens, links, hi_ends, DEADLINE_LOOKAHEAD, DEADLINE_MARGIN_S)


# ----------------------------------------------------------------------------- entities
_NUMWORD = re.compile(r"^[\d][\d,]*(\.\d+)?[kK]?$")


def _clean_tok(t: str) -> str:
    return re.sub(r"[^\w,.\-]", "", t.lower()).strip(".,")


def _is_numeric_tok(t: str) -> bool:
    from .textnorm import _kind
    if not t:
        return False
    if _NUMWORD.match(t):
        return True
    parts = [p for p in t.split("-") if p]
    return bool(parts) and all(_kind(p) is not None for p in parts)


def number_entities(tokens: Sequence[str]) -> list[dict]:
    """Number expressions in en_text with the index of their first token. Lone number words
    one..nine are not entities (convert_small=False); digits always are."""
    out, i, n = [], 0, len(tokens)
    while i < n:
        if not _is_numeric_tok(_clean_tok(tokens[i])):
            i += 1
            continue
        j = i + 1
        while j < n and not tokens[j - 1].endswith((",", ".", ";", ":", "?", "!")):
            u = _clean_tok(tokens[j])
            if _is_numeric_tok(u) or (u == "and" and j + 1 < n and _is_numeric_tok(_clean_tok(tokens[j + 1]))):
                j += 1
            else:
                break
        span = " ".join(_clean_tok(t) for t in tokens[i:j])
        for v in re.findall(r"\d+(?:\.\d+)?", canonicalize_numbers(span, convert_small=False)):
            out.append(dict(tok=i, kind="number", value=v))
        i = j
    return out


def name_entities(pairs: Sequence[Sequence]) -> list[dict]:
    """entities_v2.json 'pairs' entry [[word_index, normalised_word], ...] -> entity dicts."""
    return [dict(tok=int(i), kind="name", value=str(w)) for i, w in pairs]


def entity_refs(tokens: Sequence[str], name_pairs: Sequence[Sequence] | None,
                token_deadlines: Sequence[float]) -> list[dict]:
    ents = name_entities(name_pairs or []) + number_entities(tokens)
    for e in ents:
        e["deadline"] = float(token_deadlines[min(e["tok"], len(token_deadlines) - 1)])
    return sorted(ents, key=lambda e: (e["tok"], e["kind"]))


def hyp_entity_values(hyp_words: Sequence[str]) -> tuple[set[str], set[str]]:
    """(normalised words, canonical number values) found in a hypothesis prefix."""
    from .textnorm import number_values
    text = " ".join(hyp_words)
    return set(norm(text).split()), set(number_values(text, convert_small=True))


# ----------------------------------------------------------------------------- noise shift
def shift_clip(clip: dict, prepend_s: float) -> dict:
    """Copy of a prepped clip with every Hindi-clock time shifted by the noise prepend."""
    if not prepend_s:
        return clip
    p = float(prepend_s)
    c = dict(clip)
    c["hi_words"] = [dict(w, start=float(w["start"]) + p, end=float(w["end"]) + p) for w in clip["hi_words"]]
    c["unit_ends"] = [t + p for t in clip["unit_ends"]]
    c["checkpoints"] = [t + p for t in clip["checkpoints"]]
    c["deadlines"] = [t + p for t in clip["deadlines"]]
    c["entities"] = [dict(e, deadline=e["deadline"] + p) for e in clip["entities"]]
    c["duration"] = float(clip["duration"]) + p
    c["prepend_s"] = p
    return c


def build_clip(row: dict, main: dict, links: Sequence[Sequence[int]], name_pairs, audio_path: str) -> dict:
    """One rl_clips.jsonl row from the 8k manifest row, its main-manifest row and its links."""
    hi_words = [dict(w=w["w"], start=round(float(w["start"]), 3), end=round(float(w["end"]), 3))
                for w in main["hi_words"]]
    tokens = row["part_b"]["en_text"].split()
    units = pause_units(hi_words)
    dl = deadlines(tokens, links, hi_words)
    negs = unit_negations(hi_words, units)
    return dict(
        id=row["id"], audio=audio_path, duration=float(main["duration"]),
        synthetic=bool(main["source"].get("synthetic")), en_text=row["part_b"]["en_text"], tokens=tokens,
        hi_words=hi_words, units=units, unit_ends=[hi_words[u[-1]]["end"] for u in units],
        checkpoints=checkpoints(hi_words, units), links=[list(map(int, x)) for x in links],
        deadlines=[round(x, 4) for x in dl], unit_neg=negs, n_neg=sum(negs), has_negation=sum(negs) > 0,
        entities=entity_refs(tokens, name_pairs, dl), prepend_s=0.0,
    )
