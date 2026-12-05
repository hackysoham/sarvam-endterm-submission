from __future__ import annotations

from dataclasses import dataclass, field

# translation_method written to the metadata JSON: IndicTrans2 (NMT) + LLM stages.
TRANSLATION_METHOD = "nmt+llm"
# Used only when no LLM stage produced anything (e.g. missing API key): NMT output alone.
TRANSLATION_METHOD_NMT_ONLY = "nmt"


@dataclass
class T2TResult:
    """Output of the Text-to-Text translation stage.

    en_text -> metadata `en_text`: LLM-1 output (NMT corrected for entities / semantics).
    en_alt  -> metadata `en_alt`: LLM-2 candidates, ranked best first.
    """

    en_text: str
    en_alt: list[str] = field(default_factory=list)
    translation_method: str = TRANSLATION_METHOD
    hi_text: str = ""
    nmt_text: str = ""            # raw IndicTrans2 output (debug only, not written to the JSON)
    entities: list = field(default_factory=list)   # LLM-1 entities (debug only)
    ali_en_txt: str = ""          # alignment hint given to LLM-2 (debug only)
    al_norm: float = 0.0          # normalised average lag of the best candidate
    tau_norm: float = 0.0         # normalised tau of the best candidate
    tau_score: float = 0.0        # raw Kendall tau of the best candidate
