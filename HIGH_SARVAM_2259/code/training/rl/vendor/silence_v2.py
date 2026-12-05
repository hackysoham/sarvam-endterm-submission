"""v2 silence plan - re-exported from training_pair_construction.silence_v2 to avoid duplication.

See training_pair_construction/silence_v2.py for the full implementation and docs.
"""
import sys
from pathlib import Path

for _root in Path(__file__).resolve().parents:
    if (_root / "training_pair_construction").is_dir():
        sys.path.insert(0, str(_root))
        break

from training_pair_construction.silence_v2 import *  # noqa: F403,F401

# Ensure all public symbols are available
__all__ = [
    "FRAME_S", "SENT_END", "PUNCT", "STOPWORDS",
    "Policy", "POLICIES",
    "token_spans", "deadlines", "build_plan",
    "apply_plan", "merge_punct_tokens", "unshift_tokens",
    "gap_kind",
]