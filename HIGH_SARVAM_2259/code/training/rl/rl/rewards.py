"""Reward terms (SPEC section 4b). Pure functions on one rollout; no GPU, no I/O.

Input: a prepped clip (already shifted by its noise prepend, clipprep.shift_clip) and the rollout's
hypothesis words with start times [[word, t], ...] (gen.words_with_times: loop index * 0.08 + 0.0248).

Output (score_rollout):
  terms[name] = [(time_s, value or None), ...]   one entry per checkpoint of that term; the schedule
                depends on the clip only, so the G rollouts of one clip line up index by index.
                time = math.inf marks the final checkpoint (end of the rollout).
  guards      = raw penalty added at the final checkpoint after normalisation (SPEC 5.3)
  metrics     = eval-style numbers for logging and the probe
"""
from __future__ import annotations

import math
from collections import Counter
from functools import lru_cache
from typing import Sequence

from .clipprep import hyp_entity_values
from .textnorm import english_negations, norm, norm_words

TERMS = ("R1", "R2", "R3", "R4", "R5", "pre")
FINAL = math.inf
END_GRACE_S = 2.0
END_CAP_S = 8.0
LEN_LO, LEN_HI = 0.8, 1.3
FILLERS = ("um", "uh", "hmm", "you know")
PAUSE_GUARD_S = 3.0
LONG_PAUSE_S = 1.5        # logging only (eval A3 uses audio; this is the text-stream proxy)


@lru_cache(maxsize=4)
def _chrf(beta: int, word_order: int):
    from sacrebleu.metrics import CHRF
    return CHRF(beta=beta, word_order=word_order)


def chrf(hyp: str, ref: str, beta: int = 2, word_order: int = 0) -> float:
    """sentence chrF in [0, 1]."""
    if not ref.strip():
        return 0.0
    return _chrf(beta, word_order).sentence_score(hyp, [ref]).score / 100.0


def _prefix(words, tau: float) -> list[str]:
    return [w for w, t in words if t <= tau]


def _entity_hits(ents: Sequence[dict], hyp_words: Sequence[str]) -> int:
    names, nums = hyp_entity_values(hyp_words)
    return sum((e["value"] in nums) if e["kind"] == "number" else (e["value"] in names) for e in ents)


def _ngrams(ws, n=3):
    return Counter(tuple(ws[i:i + n]) for i in range(len(ws) - n + 1))


def guards(clip: dict, words) -> tuple[float, dict]:
    hyp = norm_words(" ".join(w for w, _ in words))
    ref = norm_words(clip["en_text"])
    ref_s = " ".join(ref)
    g, why = 0.0, {}
    ratio = len(hyp) / max(1, len(ref))
    if ratio < LEN_LO or ratio > LEN_HI:
        g -= 2.0
        why["length"] = round(ratio, 3)
    ref3 = set(_ngrams(ref))
    rep = [k for k, c in _ngrams(hyp).items() if c >= 3 and k not in ref3]
    if rep:
        g -= 2.0
        why["repetition"] = " ".join(rep[0])
    hyp_s = " " + " ".join(hyp) + " "
    n_fill = sum(hyp_s.count(f" {f} ") for f in FILLERS if f" {f} " not in f" {ref_s} ")
    if n_fill > 2:
        g -= 1.0
        why["filler"] = n_fill
    hi_last_end = clip["hi_words"][-1]["end"] if clip["hi_words"] else 0.0
    ts = [t for _, t in words]
    long_gaps = sum(1 for a, b in zip(ts, ts[1:]) if b - a > PAUSE_GUARD_S and a < hi_last_end)
    if long_gaps:
        g -= min(1.5, 0.5 * long_gaps)
        why["pause"] = long_gaps
    return g, why


def score_rollout(clip: dict, words, *, beta: int = 1, q_thres: float | None = None) -> dict:
    """All terms for one rollout. words = [[word, start_s], ...] on the (shifted) Hindi clock."""
    tokens = clip["tokens"]
    dls = clip["deadlines"]
    ck = list(clip["checkpoints"])
    hi = clip["hi_words"]
    hyp_all = [w for w, _ in words]
    terms: dict[str, list] = {k: [] for k in TERMS}

    # R1 available prefix: chrF_beta(hyp words starting <= tau, en_text tokens due by tau)
    for tau in ck:
        due = [tok for tok, d in zip(tokens, dls) if d <= tau]
        if not due:
            terms["R1"].append((tau, None))
            continue
        terms["R1"].append((tau, chrf(norm(" ".join(_prefix(words, tau))), norm(" ".join(due)), beta=beta)))

    # R2 negation count (alignment-free), at tau_{k+1} for negated units, and at final
    unit_neg = clip["unit_neg"]
    cum = 0
    for k, n in enumerate(unit_neg):
        cum += n
        if n and k + 1 < len(ck):
            tau = ck[k + 1]
            n_en = english_negations(norm_words(" ".join(_prefix(words, tau))))
            terms["R2"].append((tau, -abs(n_en - cum)))
    n_en_all = english_negations(norm_words(" ".join(hyp_all)))
    terms["R2"].append((FINAL, -abs(n_en_all - sum(unit_neg))))

    # R3 entities: entities due by tau_k, looked for in the prefix emitted by tau_{k+1}; final = all
    ents = clip.get("entities") or []
    if ents:
        for k in range(len(ck) - 1):
            due = [e for e in ents if e["deadline"] <= ck[k]]
            if due:
                terms["R3"].append((ck[k + 1], _entity_hits(due, _prefix(words, ck[k + 1])) / len(due)))
        terms["R3"].append((FINAL, _entity_hits(ents, hyp_all) / len(ents)))

    # R4 final anchor: chrF++ vs en_text
    r4 = chrf(norm(" ".join(hyp_all)), norm(clip["en_text"]), beta=2, word_order=2)
    terms["R4"].append((FINAL, r4))

    # R5 end (quality-gated)
    hi_end = hi[-1]["end"] if hi else clip["duration"]
    if not words or (q_thres is not None and r4 < q_thres):
        r5 = -END_CAP_S
    else:
        r5 = -min(END_CAP_S, max(0.0, words[-1][1] - (hi_end + END_GRACE_S)))
    terms["R5"].append((FINAL, r5))

    # pre-speech: English words starting before the first Hindi word, scored at the first checkpoint
    hi_start = hi[0]["start"] if hi else 0.0
    terms["pre"].append((ck[0] if ck else FINAL, -float(sum(1 for _, t in words if t < hi_start))))

    g, why = guards(clip, words)
    ref_n = max(1, len(norm_words(clip["en_text"])))
    ts = [t for _, t in words]
    lags = [t - d for (_, t), d in zip(words, dls)]
    metrics = dict(
        n_words=len(words), len_ratio=len(norm_words(" ".join(hyp_all))) / ref_n, chrf_pp=r4,
        first_word_s=(ts[0] - clip.get("prepend_s", 0.0)) if ts else None,     # = fast_suite (clip clock)
        end_offset_s=(ts[-1] - clip["duration"]) if ts else None,             # = fast_suite (audio end)
        lag_s=(sum(lags) / len(lags)) if lags else None,
        neg_err=-terms["R2"][-1][1], ent_recall=terms["R3"][-1][1] if ents else None,
        long_pauses=sum(1 for a, b in zip(ts, ts[1:]) if b - a > LONG_PAUSE_S),
        gated=bool(q_thres is not None and r4 < q_thres), guards=g, guard_why=why,
    )
    return dict(terms=terms, guards=g, metrics=metrics)



def is_flat(values: Sequence[Sequence[tuple]], tol: float = 1e-9) -> bool:
    """values[i] = term entries of rollout i; flat = every checkpoint has the same value in all rollouts."""
    for j in range(len(values[0])):
        col = [v[j][1] for v in values if v[j][1] is not None]
        if len(col) > 1 and max(col) - min(col) > tol:
            return False
    return True
