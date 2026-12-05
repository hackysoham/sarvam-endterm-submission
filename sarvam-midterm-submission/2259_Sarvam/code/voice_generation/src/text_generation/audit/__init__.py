"""Audit submodule."""
from .dedup import get_text_hash
from .guard import audit_text

__all__ = [
    "audit_text",
    "get_text_hash",
]
