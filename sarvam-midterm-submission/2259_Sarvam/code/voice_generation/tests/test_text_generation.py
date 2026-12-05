"""Unit tests for src.text_generation pipeline."""
import threading
from pathlib import Path
import pytest

try:
    from meeseks.text_generation import (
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
except ImportError:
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


def test_hindi_numbers_engine():
    assert hindi_num2words(0) == "शून्य"
    assert hindi_num2words(42) == "बयालीस"
    assert hindi_num2words(100) == "एक सौ"
    assert hindi_num2words(1500) == "एक हज़ार पाँच सौ"
    assert hindi_num2words(2500000) == "पच्चीस लाख"
    assert hindi_num2words(30000000) == "तीन करोड़"
    assert digits_to_words("12345") == "एक दो तीन चार पाँच"


def test_random_hindi_number_modes():
    modes = ["currency", "percentage", "pnr", "pincode", "otp", "train_no", "digits"]
    for m in modes:
        val = get_random_hindi_number(m)
        assert isinstance(val, str)
        assert len(val) > 0
        # Purity: no Latin, no digits
        passed, _ = audit_text(f"यह परीक्षण संख्या {val} है।")
        assert not any(c.isdigit() for c in val)
        assert not any("a" <= c.lower() <= "z" for c in val)


def test_gazetteers():
    assert len(CITIES) == 50
    assert len(PERSONAL_NAMES) == 120
    assert len(MONTHS) == 12
    assert len(DAYS_OF_WEEK) == 7
    assert len(TIMES_OF_DAY) == 9

    dt = get_random_hindi_date()
    assert any(m in dt for m in MONTHS)

    tm = get_random_hindi_time()
    assert tm in TIMES_OF_DAY


def test_codebook_and_archetypes():
    assert len(DOMAIN_CODEBOOK) == 12
    for dom, data in DOMAIN_CODEBOOK.items():
        assert "orgs" in data and len(data["orgs"]) > 0
        assert "products" in data and len(data["products"]) > 0
        assert "verbs" in data and len(data["verbs"]) > 0
        assert dom in DOMAIN_ARCHETYPES


def test_edge_case_spec_and_audit():
    for _ in range(30):
        spec = generate_edge_case_spec(tier="standard")
        assert "org" in spec
        assert "city" in spec
        assert "name" in spec
        assert "fallback" in spec
        passed, reason = audit_text(spec["fallback"], tier="standard")
        assert passed, f"Standard fallback failed audit: {reason} | Text: {spec['fallback']}"

    for _ in range(30):
        spec = generate_edge_case_spec(tier="long")
        assert "org" in spec
        assert "city" in spec
        assert "name" in spec
        assert "fallback" in spec
        passed, reason = audit_text(spec["fallback"], tier="long")
        assert passed, f"Long fallback failed audit: {reason} | Text: {spec['fallback']}"


def test_prompt_builder():
    spec = generate_edge_case_spec()
    prompt = build_prompt(spec)
    assert spec["org"] in prompt
    assert spec["city"] in prompt
    assert "Context:" in prompt


def test_audit_text_guard():
    # Valid standard (32 words, [28, 68] window, terminal punct, pure Devanagari)
    valid_text = (
        "मैंने भारतीय स्टेट बैंक वाराणसी शाखा से राजेश शर्मा को पचास हज़ार रुपये भेजने का "
        "प्रयास किया था लेकिन ओटीपी आने के बाद भी खाता संख्या पर लेनदेन अटक गया और अब राशि रीकंसाइल करवानी होगी।"
    )
    passed, reason = audit_text(valid_text, tier="standard")
    assert passed, f"Expected pass, got: {reason}"

    # Valid long (~70-95 words, [60, 120] window)
    long_valid_text = (
        "मैंने भारतीय स्टेट बैंक वाराणसी शाखा से राजेश शर्मा को पचास हज़ार रुपये भेजने का "
        "प्रयास किया था लेकिन ओटीपी आने के बाद भी खाता संख्या पर लेनदेन अटक गया और अब राशि रीकंसाइल करवानी होगी। "
        "चूंकि आगामी सोमवार को अन्य महत्वपूर्ण भुगतानों की देय तिथि है, इसलिए हम आग्रह करते हैं कि इस राशि को तत्काल "
        "हमारे खाते में पुनः अंतरित किया जाए ताकि किसी प्रकार की कानूनी अथवा वित्तीय असुविधा का सामना न करना पड़े।"
    )
    passed_long, reason_long = audit_text(long_valid_text, tier="long")
    assert passed_long, f"Expected long pass, got: {reason_long}"

    # Meta narration
    assert not audit_text("स्पीकर ने कहा कि हमने बिल जमा कर दिया है।")[0]

    # Latin letters
    assert not audit_text("हमने SBI बैंक में खाता खुलवा लिया है।")[0]

    # Digits
    assert not audit_text("हमने 1500 रुपये जमा कर दिए हैं।")[0]

    # Too short (< 28 words)
    assert not audit_text("हमने बैंक में पैसा जमा कर दिया।")[0]


def test_sha256_deduplication():
    t1 = "मैंने स्टेट बैंक ऑफ इंडिया में आवेदन किया था।"
    t2 = "मैंने  स्टेट बैंक ऑफ इंडिया में आवेदन किया था। "
    assert get_text_hash(t1) == get_text_hash(t2)

    t3 = "मैंने पंजाब नेशनल बैंक में आवेदन किया था।"
    assert get_text_hash(t1) != get_text_hash(t3)


def test_generate_single_sample_fallback():
    seen = set()
    lock = threading.Lock()
    rec = generate_single_sample(1, client=None, seen_hashes=seen, hash_lock=lock)
    assert rec["id"] == "SYNTH_000001"
    assert len(rec["text"]) > 0
    assert len(rec["keys"]) >= 4
    assert len(seen) == 1


def test_generate_corpus(tmp_path: Path):
    out_file = tmp_path / "test_corpus.jsonl"
    res = generate_corpus(out_file, num_samples=10, max_workers=2, api_key=None)
    assert res.exists()
    lines = res.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 10

    # Test resume: increase target to 15, should generate only 5 more
    res2 = generate_corpus(out_file, num_samples=15, max_workers=2, api_key=None)
    lines2 = res2.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines2) == 15

    # Test target already reached
    res3 = generate_corpus(out_file, num_samples=15, max_workers=2, api_key=None)
    lines3 = res3.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines3) == 15
