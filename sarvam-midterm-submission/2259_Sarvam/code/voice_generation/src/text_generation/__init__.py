"""Mr. Meeseks - 12-Domain Scaled Synthetic Hindi Text Generation Pipeline.

Inter IIT Tech Meet 15.0 - Sarvam AI Speech-to-Speech Translation (Part A)
Produces verbatim Hindi speech transcripts following IndicVoices Level 1:
- 100% Devanagari script (0 Latin characters, 0 digits).
- Conversational disfluencies, fillers, self-corrections, and SOV verb delays.
- Target audio duration: 10 to 30 seconds (calibrated word count 42 to 65 words).
- High entity density: 10-digit PNRs, 6-digit PIN codes, 4-6 digit OTPs,
  8-10 digit accounts/meters, complex Lakh/Crore rupee amounts, fractions, dates, times, cities, names.
- Zero duplicate sentences across 60 hours via Unicode NFKC + SHA-256 deduplication.
"""
from __future__ import annotations

from .audit import audit_text, get_text_hash
from .codebook import DOMAIN_ARCHETYPES, DOMAIN_CODEBOOK, FILLERS, REPAIRS
from .engine import generate_corpus, generate_single_sample
from .gazetteers import (
    CITIES,
    DAYS_OF_WEEK,
    MONTHS,
    PERSONAL_NAMES,
    TIMES_OF_DAY,
    get_random_hindi_date,
    get_random_hindi_time,
)
from .numbers import HINDI_0_TO_99, digits_to_words, get_random_hindi_number, hindi_num2words
from .specs import SYSTEM_PROMPT, build_prompt, generate_edge_case_spec

__all__ = [
    # Engine & Execution
    "generate_corpus",
    "generate_single_sample",
    # Audit & Dedup
    "audit_text",
    "get_text_hash",
    # Codebook & Disfluency
    "DOMAIN_CODEBOOK",
    "DOMAIN_ARCHETYPES",
    "FILLERS",
    "REPAIRS",
    # Gazetteers
    "CITIES",
    "PERSONAL_NAMES",
    "MONTHS",
    "DAYS_OF_WEEK",
    "TIMES_OF_DAY",
    "get_random_hindi_date",
    "get_random_hindi_time",
    # Numbers Engine
    "HINDI_0_TO_99",
    "hindi_num2words",
    "digits_to_words",
    "get_random_hindi_number",
    # Specs & Prompts
    "generate_edge_case_spec",
    "build_prompt",
    "SYSTEM_PROMPT",
]
