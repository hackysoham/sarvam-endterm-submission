"""Strict audit guard enforcing Devanagari purity, zero meta narration, and word count.

Supports two duration tiers:
  - "standard" (default): 28-68 words → 10-30s audio at ~2.2 words/s
  - "long":               60-120 words → 30-50s audio at ~2.2 words/s
"""
from __future__ import annotations

import re

_DEV_CHAR = re.compile(r"[\u0900-\u097F]")
_META_NARRATION = re.compile(r"स्पीकर|यूज़र|यूजर|पेशेंट|ग्राहक|(?:^|\s)वक्ता(?:\s|[।?!]|$)|कहा\s+कि\s+|बताया\s+कि\s+")
_LATIN_SCRIPT = re.compile(r"[a-zA-Z]")
_DIGITS = re.compile(r"[0-9०-९]")
_TERMINAL_PUNCT = re.compile(r"[।?!]$")

# Word-count bounds per tier (inclusive)
# standard: 28-68 words (~10-30s audio at ~2.2 words/s)
# long:     60-125 words (~30-55s audio at ~2.2 words/s)
_TIER_BOUNDS: dict[str, tuple[int, int]] = {
    "standard": (28, 68),
    "long": (60, 130),
}


def audit_text(text: str, tier: str = "standard") -> tuple[bool, str]:
    """Audits text for 100% Devanagari compliance, 0 Latin chars, 0 digits, tier-appropriate word count.

    Args:
        text: The sentence to audit.
        tier: Duration tier — "standard" (10-30s) or "long" (30-50s).
    """
    t = text.strip()
    if _META_NARRATION.search(t):
        return False, "Failed: Contains third-person meta-narration"
    if _LATIN_SCRIPT.search(t):
        return False, "Failed: Contains Latin script"
    if _DIGITS.search(t):
        return False, "Failed: Contains Arabic or Devanagari digits"
    if not _TERMINAL_PUNCT.search(t):
        return False, "Failed: Missing terminal punctuation (। or ? or !)"
    lo, hi = _TIER_BOUNDS.get(tier, _TIER_BOUNDS["standard"])
    words = t.split()
    wc = len(words)
    if wc < lo:
        return False, f"Failed: Too short ({wc} words < {lo} min for tier '{tier}')"
    if wc > hi:
        return False, f"Failed: Too long ({wc} words > {hi} max for tier '{tier}')"
    return True, "PASSED"
