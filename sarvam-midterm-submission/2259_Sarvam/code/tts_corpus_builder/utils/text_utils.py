"""
utils/text_utils.py
───────────────────
Text analysis and script validation helpers for Hindi / Hinglish corpus processing.
"""

def is_devanagari_text(text: str, min_chars: int = 10, min_ratio: float = 0.20) -> bool:
    """
    Check if the text contains a sufficient proportion of Devanagari characters (U+0900 to U+097F).
    Filters out transcripts that were inadvertently downloaded in English / Latin script.
    """
    if not text:
        return False
    dev_count = sum(1 for c in text if '\u0900' <= c <= '\u097F')
    if dev_count < min_chars:
        return False
    alpha_count = sum(1 for c in text if c.isalpha() or ('\u0900' <= c <= '\u097F'))
    if alpha_count == 0:
        return False
    return (dev_count / alpha_count) >= min_ratio


def devanagari_ratio(text: str) -> float:
    """Returns the fraction of alphabetic characters that belong to the Devanagari Unicode block."""
    if not text:
        return 0.0
    dev_count = sum(1 for c in text if '\u0900' <= c <= '\u097F')
    alpha_count = sum(1 for c in text if c.isalpha() or ('\u0900' <= c <= '\u097F'))
    return dev_count / max(alpha_count, 1)
