"""Thread-safe Unicode NFKC + SHA-256 deduplication hashing."""
from __future__ import annotations

import hashlib
import re
import unicodedata


def get_text_hash(text: str) -> str:
    """Computes a SHA-256 hash of NFKC-normalized Devanagari text for deduplication."""
    norm = unicodedata.normalize("NFKC", text)
    cleaned = re.sub(r"[\u0964\u0965\s\W_]+", "", norm)
    devanagari_only = re.sub(r"[^\u0900-\u097F]", "", cleaned)
    return hashlib.sha256(devanagari_only.encode("utf-8")).hexdigest()
