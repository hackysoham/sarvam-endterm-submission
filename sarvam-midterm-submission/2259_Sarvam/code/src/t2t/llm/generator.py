from __future__ import annotations

import logging
import re
from typing import Callable, Sequence

from src.t2t.llm.client import (
    DEFAULT_BASE_URL,
    DEFAULT_GEN_MODEL,
    DEFAULT_RPM,
    RateLimiter,
    call_llm,
    get_llm_client,
    parse_json,
)
from src.t2t.prompt import load_system_prompt

log = logging.getLogger(__name__)


# Devanagari digits never appear in English output; normalise them before comparing.
_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def numbers_preserved(hi_txt: str, cand: str) -> bool:
    """Every number in the Hindi must appear, as a whole number, in the candidate.

    Commas inside numbers are dropped on both sides so Indian grouping ("3,45,000")
    counts as one number, and "15" is not "found" inside "150".
    Numbers written as words (पचास हज़ार) are not checked.
    """
    hi_plain = re.sub(r"(?<=[0-9]),(?=[0-9])", "", hi_txt.translate(_DEV_DIGITS))
    cand_plain = re.sub(r"(?<=[0-9]),(?=[0-9])", "", cand)
    for n in re.findall(r"[0-9]+", hi_plain):
        if not re.search(rf"(?<![0-9]){n}(?![0-9])", cand_plain):
            return False
    return True


def passes_basic_checks(hi_txt: str, cand: str, en_txt: str) -> bool:
    """Verify that numerals are preserved and length ratio is reasonable."""
    if not numbers_preserved(hi_txt, cand):
        return False
    ratio = len(cand.split()) / max(1, len(en_txt.split()))
    return 0.7 <= ratio <= 1.5


def rank_candidates(
    hi_txt: str,
    candidates: Sequence[str],
    en_txt: str,
    scores_fn: Callable[[str, str], dict],
    min_cov_ratio: float | None = 0.9,
) -> tuple[list[dict], list[dict], dict]:
    """Rank candidates by latency, then monotonicity.

    Sort key: lowest normalised average lag (al_norm, 3 decimals) first; ties are broken
    by higher normalised tau (tau_norm).

    Lag (like tau) improves when content is dropped, so a candidate whose alignment
    coverage falls more than (1 - min_cov_ratio) below en_txt's coverage is moved to
    `dropped` instead of being ranked. Pass min_cov_ratio=None to switch this off.

    `scores_fn(hi, en)` returns a dict with al_norm, tau_norm, coverage (see scoring.tau).
    Returns (ranked, dropped, ref): lists of {"text": ..., **scores}, best first, and
    the scores of en_txt itself.
    """
    ref = scores_fn(hi_txt, en_txt)
    ranked: list[dict] = []
    dropped: list[dict] = []
    for c in candidates:
        row = {"text": c, **scores_fn(hi_txt, c)}
        if min_cov_ratio is not None and row["coverage"] < min_cov_ratio * ref["coverage"]:
            dropped.append(row)
        else:
            ranked.append(row)
    ranked.sort(key=lambda r: (round(r["al_norm"], 3), -r["tau_norm"]))
    return ranked, dropped, ref


class LLMCandidateGenerator:
    """LLM-2: generates 3 diverse monotonic English candidates (ranking is done by rank_candidates)."""

    def __init__(
        self,
        model: str = DEFAULT_GEN_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        rpm: int = DEFAULT_RPM,
        api_key: str | None = None,
        system_prompt: str | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.limiter = RateLimiter(rpm)
        self.api_key = api_key
        self.system_prompt = system_prompt or load_system_prompt()
        self._client = None

    @property
    def client(self):
        if self._client is None:
            self._client = get_llm_client(self.api_key, self.base_url)
        return self._client

    def generate_candidates(
        self,
        hi_txt: str,
        en_txt: str,
        alignment_hint: str,
        retries: int = 2,
    ) -> list[str]:
        """LLM-2: generate 3 diverse monotonic candidate translations.

        Inputs are the Hindi transcript, the LLM-1 corrected English (en_txt) and the
        sentence aligner's output (alignment_hint). The scoring metric is deliberately
        NOT sent to the model: telling it how it is scored makes it game the metric.
        """
        client = self.client
        if client is None:
            log.warning("LLM client not available (missing API key). Falling back to MT output.")
            return []

        parts = [
            f"hi_txt: {hi_txt}",
            f"en_txt: {en_txt}",
            f"alignment_hint:\n{alignment_hint}",
        ]
        user = "\n\n".join(parts)

        for attempt in range(retries + 1):
            try:
                raw = call_llm(client, self.limiter, self.model, self.system_prompt, user,
                               attempt_id=attempt)
                parsed = parse_json(raw)
                cands = parsed.get("candidates", [])
            except Exception as e:
                log.warning("LLM-2 candidate generation attempt failed: %s", e)
                continue

            seen: set[str] = set()
            out: list[str] = []
            for c in cands:
                cand_str = c.strip() if isinstance(c, str) else ""
                if cand_str and cand_str not in seen and passes_basic_checks(hi_txt, cand_str, en_txt):
                    seen.add(cand_str)
                    out.append(cand_str)
            if out:
                return out

        return []
