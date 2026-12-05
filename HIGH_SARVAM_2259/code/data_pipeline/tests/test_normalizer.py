from __future__ import annotations

import pytest

from src.normalizer import (
    ensure_sentence_final_punctuation,
    normalize_indic_verbatim,
    to_devanagari_numerals,
)


def test_to_devanagari_numerals() -> None:
    text = "Room 102 on 3rd floor, phone 9876543210"
    converted = to_devanagari_numerals(text)
    assert "१०२" in converted
    assert "३" in converted
    assert "९८७६५४३२१०" in converted
    assert "1" not in converted
    assert "9" not in converted


def test_normalize_indic_verbatim_preserves_fillers_and_repetitions() -> None:
    # Verbatim Hindi utterance with fillers and repeated words
    raw = "अह, मतलब   जैसे भाई थे और वो धीरे  धीरे हाँ हाँ बोल रहे थे।"
    normalized = normalize_indic_verbatim(raw)

    # Check fillers preserved
    assert "अह" in normalized
    assert "मतलब" in normalized
    assert "जैसे" in normalized

    # Check repetitions preserved
    assert "धीरे धीरे" in normalized
    assert "हाँ हाँ" in normalized


def test_ensure_sentence_final_punctuation() -> None:
    assert ensure_sentence_final_punctuation("नमस्ते दुनिया") == "नमस्ते दुनिया।"
    assert ensure_sentence_final_punctuation("क्या हाल है?") == "क्या हाल है?"
    assert ensure_sentence_final_punctuation("वाह!") == "वाह!"
    assert ensure_sentence_final_punctuation("") == ""
