from __future__ import annotations

from pathlib import Path

PROMPT_PATH = Path(__file__).parent / "system_prompt.txt"
ENTITY_PROMPT_PATH = Path(__file__).parent / "entity_prompt.txt"


def load_system_prompt() -> str:
    """Load the LLM-2 Hindi-to-English simultaneous translation system prompt."""
    if not PROMPT_PATH.exists():
        raise FileNotFoundError(f"System prompt file not found at {PROMPT_PATH}")
    return PROMPT_PATH.read_text(encoding="utf-8")


def load_entity_prompt() -> str:
    """Load the LLM-1 (entity / semantic correction of the NMT output) system prompt."""
    if not ENTITY_PROMPT_PATH.exists():
        raise FileNotFoundError(f"Entity prompt file not found at {ENTITY_PROMPT_PATH}")
    return ENTITY_PROMPT_PATH.read_text(encoding="utf-8")
