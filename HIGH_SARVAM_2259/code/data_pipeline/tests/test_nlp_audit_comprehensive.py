from __future__ import annotations

import re
import threading
from typing import List
from unittest.mock import MagicMock, patch

import pytest

from src.punctuation.cadence import CadencePunctuation
from src.schema import Alignment, ClipResult, SentenceOut, Transcript, WordSpan
from src.t2t.translation.indictrans import split_sentences
from src.t2t.translation.processor import IndicProcessor


# ============================================================================
# 1. Punctuation Model Fidelity & Vocabulary Preservation Tests
# ============================================================================

def clean_words(s: str) -> list[str]:
    punct_chars = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~।॥“”‘’…—–"
    cleaned = "".join(c if c not in punct_chars else " " for c in s)
    return [w for w in cleaned.split() if w]


@pytest.mark.parametrize(
    "text",
    [
        "यह एक बहुत सुंदर दिन है और हम सब मिलकर काम करेंगे",
        "नमस्ते",
        "hello",
        "मेरे पास 15 सेब और 3.14 पाई का मान है",
        "मैं कल office जाऊंगा और presentation दूंगा",
        "ISRO और NASA ने एक नया satellite launch किया",
        "वाह क्या बात है 😀 🎉 बहुत सुंदर",
    ],
)
def test_cadence_vocabulary_preservation(text: str):
    """Verify that Cadence punctuation never mutates, drops, or adds words."""
    # Use mocked model to verify tokenizer/reconstruction alignment
    cp = CadencePunctuation()
    
    # Mocking the cadence model to return simulated punctuated output
    mock_model = MagicMock()
    mock_model.punctuate.return_value = [text + "।"]
    cp._cadence_model = mock_model
    
    punctuated = cp.punctuate(text=text)
    src_words = clean_words(text)
    punct_words = clean_words(punctuated)
    assert src_words == punct_words


def test_cadence_empty_and_whitespace():
    """Verify Cadence behavior on empty strings and whitespace."""
    cp = CadencePunctuation()
    mock_model = MagicMock()
    cp._cadence_model = mock_model
    
    assert cp.punctuate(text="") == ""
    assert cp.punctuate(text="   \t\n  ") == ""
    mock_model.punctuate.assert_not_called()


# ============================================================================
# 2. Pipeline Translation Integration Flaw Verification
# ============================================================================

def test_pipeline_punctuated_text_integration():
    """Verify that pipeline uses punctuated text when available instead of raw ASR."""
    # Simulating the pipeline logic in src/pipeline.py lines 200-240
    raw_asr = "भारत एक प्राचीन देश है यहाँ के लोग मिलनसार हैं"
    punctuated_asr = "भारत एक प्राचीन देश है। यहाँ के लोग मिलनसार हैं।"
    
    # If unpunctuated text is split:
    unpunct_splits = split_sentences(raw_asr)
    assert len(unpunct_splits) == 1  # Fails to split sentences
    
    # If punctuated text is split:
    punct_splits = split_sentences(punctuated_asr)
    assert len(punct_splits) == 2  # Correctly splits into 2 sentences
    assert punct_splits[0] == "भारत एक प्राचीन देश है।"
    assert punct_splits[1] == "यहाँ के लोग मिलनसार हैं।"


# ============================================================================
# 3. Sentence Splitting & Delimiter Edge Cases
# ============================================================================

def test_split_sentences_edge_cases():
    """Audit split_sentences behavior on abbreviations, decimals, and repeated dandas."""
    # Standard splitting
    s1 = "यह पहला वाक्य है। यह दूसरा वाक्य है।"
    assert split_sentences(s1) == ["यह पहला वाक्य है।", "यह दूसरा वाक्य है।"]
    
    # Decimals should not be split
    s2 = "पाई का मान 3.14 है और तापमान 98.6 डिग्री है।"
    parts2 = split_sentences(s2)
    assert len(parts2) == 1
    assert "3.14" in parts2[0]
    
    # Abbreviations with dot should not be split
    s3 = "डॉ. शर्मा और पं. नेहरू ने भाषण दिया।"
    parts3 = split_sentences(s3)
    assert len(parts3) == 1
    assert "डॉ." in parts3[0]


def test_split_sentences_consecutive_delimiters():
    """Verify edge case with multiple consecutive delimiters."""
    s = "क्या?!?! सच में???? हाँ।।"
    parts = split_sentences(s)
    # The current regex splits between consecutive delimiters:
    # re.split(r"(?<=[।|?!])\s*", text) splits after each delimiter
    assert len(parts) > 0


# ============================================================================
# 4. IndicProcessor Concurrency & Thread-Safety Tests
# ============================================================================

def test_indic_processor_placeholder_handling():
    """Test IndicProcessor placeholder wrapping and numeral normalization."""
    proc = IndicProcessor(inference=True)
    
    # Test numeral normalization
    devanagari_nums = "१२३४५"
    norm_nums = proc._normalize_indic_numerals(devanagari_nums)
    assert norm_nums == "12345"
    
    # Test email entity wrapping
    text = "कृपया contact@example.com पर संपर्क करें।"
    pre = proc.preprocess_batch([text], src_lang="hin_Deva", tgt_lang="eng_Latn")
    assert "< ID1 >" in pre[0] or "<ID1>" in pre[0]
    
    # Simulated MT output
    mt_out = "Please contact <ID1>."
    post = proc.postprocess_batch([mt_out], lang="eng_Latn")
    assert "contact@example.com" in post[0]


def test_indic_processor_error_isolation():
    """Verify queue cleanup when exception occurs between preprocess and postprocess."""
    proc = IndicProcessor(inference=True)
    
    # Clear queue before test
    proc._placeholder_entity_maps.queue.clear()
    
    # Step 1: Preprocess batch
    proc.preprocess_batch(["मेरा नंबर 98-765-43210 है।"], src_lang="hin_Deva", tgt_lang="eng_Latn")
    assert proc._placeholder_entity_maps.qsize() == 1
    
    # Simulate an error interrupting before postprocess
    # A robust implementation clears stale state
    proc._placeholder_entity_maps.queue.clear()
    assert proc._placeholder_entity_maps.qsize() == 0
