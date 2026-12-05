from __future__ import annotations

import logging

from src.t2t.llm.client import (
    DEFAULT_BASE_URL,
    DEFAULT_GEN_MODEL,
    DEFAULT_RPM,
    RateLimiter,
    call_llm,
    get_llm_client,
    parse_json,
)
from src.t2t.llm.generator import numbers_preserved
from src.t2t.prompt import load_entity_prompt

log = logging.getLogger(__name__)


class EntityCorrector:
    """LLM-1: checks the NMT output against the Hindi (nouns/entities and other
    semantic errors) and returns the corrected natural English sentence."""

    def __init__(
        self,
        model: str = DEFAULT_GEN_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        rpm: int = DEFAULT_RPM,
        api_key: str | None = None,
        system_prompt: str | None = None,
        limiter: RateLimiter | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        # Share one limiter with LLM-2 so both stay under the same requests-per-minute cap.
        self.limiter = limiter or RateLimiter(rpm)
        self.api_key = api_key
        self.system_prompt = system_prompt or load_entity_prompt()
        self._client = None

    @property
    def client(self):
        if self._client is None:
            self._client = get_llm_client(self.api_key, self.base_url)
        return self._client

    @staticmethod
    def _acceptable(hi_txt: str, nmt_en: str, corrected: object) -> bool:
        """Reject an LLM-1 answer that is empty, drops numbers or drifts a lot in length."""
        if not isinstance(corrected, str) or not corrected.strip():
            return False
        if not numbers_preserved(hi_txt, corrected):
            return False
        ratio = len(corrected.split()) / max(1, len(nmt_en.split()))
        return 0.6 <= ratio <= 1.6

    def correct(self, hi_txt: str, nmt_en: str, retries: int = 2) -> dict:
        """Return {"entities": [...], "corrected_sentence": str, "ok": bool}.

        On any failure (no API key, bad JSON, rejected answer) corrected_sentence is
        the unchanged NMT output and ok is False.
        """
        fallback = {"entities": [], "corrected_sentence": nmt_en, "ok": False}
        client = self.client
        if client is None:
            log.warning("LLM client not available (missing API key). Skipping entity correction.")
            return fallback

        # Output format (entities / relation_fixes / corrected_sentence) is defined by the
        # system prompt; only corrected_sentence and entities are consumed here.
        user = f"HINDI: {hi_txt}\nNMT_ENGLISH: {nmt_en}"
        for attempt in range(retries + 1):
            try:
                raw = call_llm(client, self.limiter, self.model, self.system_prompt, user,
                               attempt_id=attempt)
                parsed = parse_json(raw)
            except Exception as e:
                log.warning("LLM-1 entity correction attempt failed: %s", e)
                continue
            corrected = parsed.get("corrected_sentence")
            if not self._acceptable(hi_txt, nmt_en, corrected):
                log.warning("LLM-1 answer rejected (empty / numbers changed / length drift).")
                continue
            ents = parsed.get("entities")
            return {
                "entities": ents if isinstance(ents, list) else [],
                "corrected_sentence": corrected.strip(),
                "ok": True,
            }
        return fallback
