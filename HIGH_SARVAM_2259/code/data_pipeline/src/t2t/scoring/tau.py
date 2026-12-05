from __future__ import annotations

import logging
from typing import Optional

from scipy.stats import kendalltau

from src.t2t.alignment.aligner import CrossLingualWordAligner, tokenize

log = logging.getLogger(__name__)

__all__ = [
    "TauScorer",
    "tau",
    "tokenize",
    "average_lag",
    "normalized_tau",
    "order_scores",
]


# ---------------------------------------------------------------------------
# Pure scoring functions: they take the links of ONE alignment, so every metric
# of a candidate comes from the same alignment.
# ---------------------------------------------------------------------------
def _reads_needed(n_tgt: int, links: list[tuple[int, int]]) -> list[int]:
    """g[t] = how many Hindi words must have been heard before English word t can be spoken:
    the furthest Hindi word aligned to English words 0..t (running max). Unaligned English
    words ("a", "the", "uh") inherit the previous value. At least 1 word is always needed.
    """
    furthest: dict[int, int] = {}
    for s_, t_ in links:
        furthest[t_] = max(furthest.get(t_, 0), s_ + 1)
    g: list[int] = []
    cur = 0
    for t_ in range(n_tgt):
        cur = max(cur, furthest.get(t_, 0))
        g.append(max(cur, 1))
    return g


def average_lag(n_src: int, n_tgt: int, links: list[tuple[int, int]]) -> dict:
    """Latency of a translation.

    al       average number of Hindi words the English lags behind an ideal steady-pace
             interpreter, over ALL English words. Lower = lower latency.
    al_norm  al / n_src, comparable across sentence lengths. Used for ranking.
    ap       average fraction of the Hindi heard before each English word (0..1].
    g        per-English-word read counts (for debugging).
    (The STACL paper's AL stops averaging once the whole Hindi has been heard; for comparing
    candidates offline that can rank wrongly, so all English words are averaged here.)
    """
    if n_src == 0 or n_tgt == 0:
        return {"al": 0.0, "al_norm": 0.0, "ap": 1.0, "g": []}
    g = _reads_needed(n_tgt, links)
    rate = n_tgt / n_src
    al = sum(g[t_] - t_ / rate for t_ in range(n_tgt)) / n_tgt
    return {"al": al, "al_norm": al / n_src, "ap": sum(g) / (n_src * n_tgt), "g": g}


def normalized_tau(n_src: int, n_tgt: int, links: list[tuple[int, int]], k: float = 5.0) -> dict:
    """Length-normalised Kendall's tau.

    tau       raw Kendall's tau-b in [-1, 1]
    coverage  harmonic mean of the aligned-Hindi and aligned-English fractions (0..1);
              drops when content is missing
    tau_norm  0..1: tau mapped to [0, 1], shrunk toward 0.5 when there are few links
              (confidence = n_links / (n_links + k)), times coverage. Higher = more monotone.
    """
    out = {"tau": 0.0, "coverage": 0.0, "tau_norm": 0.0, "n_links": len(links)}
    if n_src < 2 or n_tgt < 2 or len(links) < 2:
        return out
    links = sorted(links)
    t, _ = kendalltau([s_ for s_, _ in links], [t_ for _, t_ in links])
    t = 0.0 if t != t else float(t)
    cov_s = len({s_ for s_, _ in links}) / n_src
    cov_t = len({t_ for _, t_ in links}) / n_tgt
    coverage = 0.0 if cov_s + cov_t == 0 else 2 * cov_s * cov_t / (cov_s + cov_t)
    confidence = len(links) / (len(links) + k)
    shrunk = 0.5 + ((t + 1) / 2 - 0.5) * confidence
    out.update(tau=t, coverage=coverage, tau_norm=shrunk * coverage)
    return out


def order_scores(src: list[str], tgt: list[str], links: list[tuple[int, int]]) -> dict:
    """Lag and normalised tau for one translation, from one alignment."""
    lag = average_lag(len(src), len(tgt), links)
    tn = normalized_tau(len(src), len(tgt), links)
    return {
        "al": lag["al"], "al_norm": lag["al_norm"], "ap": lag["ap"],
        "tau": tn["tau"], "tau_norm": tn["tau_norm"], "coverage": tn["coverage"],
    }


class TauScorer:
    """Scores word-order monotonicity of an English translation against its Hindi source.

    Uses the shared CrossLingualWordAligner, so scores come from the same alignment
    that produced the LLM-2 hint.
    """

    def __init__(
        self,
        aligner: CrossLingualWordAligner | None = None,
        device: Optional[str] = None,
    ) -> None:
        self.aligner = aligner or CrossLingualWordAligner(device=device)

    @property
    def device(self) -> str:
        return self.aligner.device

    def load(self, device: Optional[str] = None) -> None:
        self.aligner.load(device)

    def order_scores(self, hindi_text: str, english_text: str) -> dict:
        """al, al_norm, ap, tau, tau_norm, coverage for (hindi, english)."""
        src, tgt, links = self.aligner.get_links(hindi_text, english_text)
        return order_scores(src, tgt, links)

    def score(self, hindi_text: str, english_text: str) -> float:
        """Raw Kendall's tau (+1 monotone, -1 reversed); 0.0 if too few links."""
        return float(self.order_scores(hindi_text, english_text)["tau"])


_default_tau_scorer: TauScorer | None = None


def tau(hindi_text: str, english_text: str) -> float:
    """Convenience function calculating tau monotonicity score."""
    global _default_tau_scorer
    if _default_tau_scorer is None:
        _default_tau_scorer = TauScorer()
    return _default_tau_scorer.score(hindi_text, english_text)
