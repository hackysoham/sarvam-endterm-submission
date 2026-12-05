"""Regression tests for transcript-matching edge cases found in the multi-agent audit.

Every "hyp" below is the kind of text Whisper large-v3 produced on real OmniVoice audio.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from meeseks.quality.keep_rule import decide
from meeseks.text.match import check_clip, key_hit, wer_cer
from meeseks.text.normalize import norm, normalize_whisper_to_devanagari


# --- wrong numbers must never be accepted -------------------------------------------------

@pytest.mark.parametrize("key, hyp", [
    ("नौ आठ सात छह पाँच चार तीन दो एक शून्य", "मेरा नंबर 9876543219 है।"),   # last digit wrong
    ("एक दो तीन चार पाँच छह", "ओटीपी 123457 है।"),                             # wrong OTP
    ("पाँच सौ सात", "कमरा नंबर 560 में।"),                                       # wrong amount
    ("छह सात आठ नौ", "ओटीपी 56789 है।"),                                         # code inside a longer one
    ("एक दो तीन चार", "11234"),
    ("100", "1000 रुपये"),
    ("12,345", "112345"),
    ("पचास", "पचासी लोग"),                                                        # 50 inside 85
    ("चालीस", "उनचालीस"),
    ("पचास हज़ार रुपये", "दो लाख पचास हज़ार रुपये दिए।"),                        # part of a bigger amount
    ("पाँच लाख रुपये", "पौने पाँच लाख रुपये"),
])
def test_wrong_or_partial_numbers_are_rejected(key, hyp):
    assert not key_hit(key, hyp, fuzzy=75)
    assert not key_hit(key, hyp, fuzzy=None)


def test_different_person_is_not_fuzzy_matched():
    assert not key_hit("रोहन शर्मा", "मोहन वर्मा को पैसे भेजो।", fuzzy=75)


# --- correctly spoken entities in Whisper's spellings must be accepted ---------------------

@pytest.mark.parametrize("key, hyp", [
    ("नौ आठ सात छह पाँच चार तीन दो एक शून्य", "मेरा नंबर 98765 43210 है"),
    ("छह छह चार एक तीन नौ पाँच तीन सात छह सात", "उपभोक्ता आईडी 664-1395-3767 है"),
    ("पौने पाँच लाख रुपये", "बिल पौने 5 लाख रुपे बताया गया"),
    ("सात हज़ार आठ सौ रुपये", "मतलब 7,800 रूपे बताया"),
    ("दो लाख रुपये", "सही दाम 2,00,000 रूबे निकला"),
    ("दो लाख रुपये", "2 लाख र�ுपे"),                                # U+FFFD + Tamil u-sign
    ("तिरेपन हज़ार रुपये", "मैंने 53000 रुपये भेजे"),                            # 53 spelled two ways
    ("सत्तासी हज़ार रुपये", "कुल 87000 रुपये"),                                   # 87 spelled two ways
    ("सुबह नौ बजे", "सुबह 9:00 बजे आना"),
    ("सुबह नौ बजे", "सुभा 9 बजे"),
    ("तीन बजकर पंद्रह मिनट", "3:15 पर"),
    ("अठारह फ़रवरी दो हज़ार पच्चीस", "18 फर्वरी 2025 को"),
    ("नहीं नहीं माफ़ कीजिए", "नहीं-नहीं माफ कीजिये"),
    ("नहीं", "वो नहیں आया"),                                                      # Urdu yeh + noon ghunna
    ("अपर्णा भट्टाचार्य", "तकनीशियन अपर्णा भटाचार्य आया"),                       # fuzzy name still works
])
def test_correct_entities_in_whisper_spelling_are_accepted(key, hyp):
    assert key_hit(key, hyp, fuzzy=75)


# --- error rate: equal values in different forms cost nothing ------------------------------

@pytest.mark.parametrize("ref, hyp", [
    ("डेढ़ लाख रुपये दो।", "1.5 लाख रुपये दो।"),
    ("साढ़े पाँच बजे आना।", "5:30 बजे आना।"),
    ("पंद्रह सौ रुपये।", "1500 रुपये।"),
])
def test_equal_number_forms_have_zero_cer(ref, hyp):
    _, cer = wer_cer(ref, normalize_whisper_to_devanagari(hyp, "compound"))
    assert cer == 0.0


def test_wer_cer_edge_cases():
    w, c = wer_cer("", "कुछ")
    assert math.isnan(w) and math.isnan(c)
    assert wer_cer("एक दो तीन", "") == (1.0, 1.0)
    assert wer_cer("राम घर गया", "राम घर गया") == (0.0, 0.0)


def test_check_clip_keeps_correct_clip_and_rejects_wrong_otp():
    text = "मेरा ओटीपी एक दो तीन चार पाँच छह है।"
    keys = ["एक दो तीन चार पाँच छह"]
    ok, _ = decide(check_clip(text, keys, "मेरा ओटीपी 123456 है।"))
    bad, _ = decide(check_clip(text, keys, "मेरा ओटीपी 123457 है।"))
    assert ok and not bad


# --- keep rule ------------------------------------------------------------------------------

def test_keep_rule_numpy_nan_and_missing_fields():
    assert decide({"cer": np.float32("nan"), "keys_total": 1, "all_keys": True})[0] is False
    ok, _ = decide({"cer": np.float64(0.1), "keys_total": 1, "all_keys": False, "missed": None})
    assert ok is True and type(ok) is bool


def test_keep_rule_matlab_is_not_the_negation_mat():
    # "मतलब" contains "मत" (don't) but is not a negation: a name-like miss can be forgiven
    ok, reason = decide({"cer": 0.05, "keys_total": 2, "all_keys": False, "missed": ["मेरा मतलब था"]})
    assert ok, reason
    ok, reason = decide({"cer": 0.05, "keys_total": 2, "all_keys": False, "missed": ["पचास रुपये"]})
    assert not ok and "> 0.2" not in reason  # message no longer claims a CER failure


def test_norm_strips_foreign_script_debris():
    assert norm("नहیں करनے 2 लाख र�ுपे") == norm("नहीं करने 2 लाख रुपये")


def test_perfect_transcripts_always_pass():
    """A transcript identical to the sentence must find every key with zero CER (no false rejects)."""
    import random
    import threading
    from meeseks.text_generation.engine.runner import generate_single_sample

    random.seed(11)
    for i in range(1500):
        s = generate_single_sample(i, tier="standard" if i % 5 < 3 else "long", seen_hashes=set(), hash_lock=threading.Lock())
        c = check_clip(s["text"], s["keys"], s["text"])
        assert c["all_keys"] and c["cer"] == 0.0, (s["text"], c["missed"])
        assert decide(c)[0]


def test_key_followed_by_a_number_is_still_found():
    assert key_hit("एक सेकंड, सही संख्या है", "एक सेकंड, सही संख्या है सात आठ नौ दो")
