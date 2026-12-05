"""Specs submodule."""
from .archetypes import generate_edge_case_spec
from .prompts import SYSTEM_PROMPT, build_prompt
from .templates import TEMPLATE_POOLS, DISFLUENT_POOLS, LONG_TEMPLATE_POOLS, LONG_DISFLUENT_POOLS

__all__ = [
    "generate_edge_case_spec",
    "SYSTEM_PROMPT",
    "build_prompt",
    "TEMPLATE_POOLS",
    "DISFLUENT_POOLS",
    "LONG_TEMPLATE_POOLS",
    "LONG_DISFLUENT_POOLS",
]
