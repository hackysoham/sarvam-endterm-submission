"""
Pipeline 1: 12-Domain Scaled Synthetic Hindi Codebook & Text Generator
Inter IIT Tech Meet 15.0 - Sarvam AI Speech-to-Speech Translation (Part A)

This module provides backwards compatibility and CLI execution for the
modularized text generation pipeline under `src.text_generation`.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Add project root to sys.path if invoked standalone
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.text_generation import (
    DOMAIN_ARCHETYPES,
    DOMAIN_CODEBOOK,
    FILLERS,
    REPAIRS,
    CITIES,
    PERSONAL_NAMES,
    MONTHS,
    DAYS_OF_WEEK,
    TIMES_OF_DAY,
    get_random_hindi_date,
    get_random_hindi_time,
    HINDI_0_TO_99,
    hindi_num2words,
    digits_to_words,
    get_random_hindi_number,
    generate_edge_case_spec,
    build_prompt,
    SYSTEM_PROMPT,
    audit_text,
    get_text_hash,
    generate_single_sample,
    generate_corpus,
)
from src.text_generation.cli import main

__all__ = [
    "DOMAIN_ARCHETYPES",
    "DOMAIN_CODEBOOK",
    "FILLERS",
    "REPAIRS",
    "CITIES",
    "PERSONAL_NAMES",
    "MONTHS",
    "DAYS_OF_WEEK",
    "TIMES_OF_DAY",
    "get_random_hindi_date",
    "get_random_hindi_time",
    "HINDI_0_TO_99",
    "hindi_num2words",
    "digits_to_words",
    "get_random_hindi_number",
    "generate_edge_case_spec",
    "build_prompt",
    "SYSTEM_PROMPT",
    "audit_text",
    "get_text_hash",
    "generate_single_sample",
    "generate_corpus",
    "main",
]

if __name__ == "__main__":
    sys.exit(main())
