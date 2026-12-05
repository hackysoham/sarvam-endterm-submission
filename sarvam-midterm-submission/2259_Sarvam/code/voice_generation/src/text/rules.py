"""Problem statement transcript text rules and validators."""
from __future__ import annotations

import re
import unicodedata

SENTENCE_FINAL = ("।", "?", "!", ".", "॥")
_DIGIT = re.compile(r"[0-9०-९]")
_LATIN = re.compile(r"[A-Za-z\u00C0-\u024F]")


def text_issues(text: str) -> list[str]:
    """Check text against PS rules: no digits, no Latin letters, ends with punctuation."""
    if not text or not text.strip():
        return ["empty hi_text"]
    t = text.strip()
    t_core = t.rstrip("\"'“”‘’()[]{}")
    issues: list[str] = []
    if not (t.endswith(SENTENCE_FINAL) or t_core.endswith(SENTENCE_FINAL)):
        issues.append("hi_text must end with sentence-final punctuation")
    if _DIGIT.search(t):
        issues.append("hi_text contains digits; the PS wants numbers written as spoken words")
    # NFKC first, so full-width 'Ｉ' or the ligature 'ﬁ' count as Latin letters too
    if _LATIN.search(unicodedata.normalize("NFKC", t)):
        issues.append("hi_text contains Latin letters; the PS wants English words written in Devanagari")
    return issues


def is_valid_text(text: str) -> bool:
    """Return True if text passes all PS rules without any issues."""
    return len(text_issues(text)) == 0
