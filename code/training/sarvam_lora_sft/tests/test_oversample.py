import json

import pytest

from sarvam_lora_sft import oversample
from sarvam_lora_sft.augment_cache import AugmentationSettings, choose_variant

ROWS = {
    "a": {"id": "a", "eval_stream": "real", "duration": 12.0, "challenge_tags": {"is_challenge_numbers": True}},
    "b": {"id": "b", "eval_stream": "real", "duration": 31.0, "challenge_tags": {"is_challenge_long_lag": True}},
    "c": {"id": "c", "eval_stream": "synthetic", "duration": 35.0, "challenge_tags": {"is_challenge_long_lag": True}},
    "d": {"id": "d", "eval_stream": "real", "duration": 11.0, "challenge_tags": {"is_challenge_numbers": False}},
}
RULES = [
    {"eval_stream": "real", "min_duration": 20, "factor": 2},
    {"eval_stream": "real", "tag": "is_challenge_long_lag", "factor": 3},
    {"eval_stream": "real", "tag": "is_challenge_numbers", "factor": 2},
]


def test_factors_use_max_not_product_and_ignore_unknown():
    assert oversample.repeat_factors(["a", "b", "c", "d", "zz"], RULES, ROWS) == [2, 3, 1, 1, 1]


def test_expand_and_copy_keys():
    items, copies = oversample.expand(["a", "b"], [2, 1])
    assert items == ["a", "a", "b"] and copies == [0, 1, 0]
    assert oversample.variant_key("a", 0) == "a"
    assert oversample.variant_key("a", 1) != "a"


def test_copies_draw_independent_variants():
    settings = AugmentationSettings(enabled=True, variants=2, seed=7, config_sha256="x")
    draws = {(choose_variant(settings, 0, oversample.variant_key(f"p{i}", 0)),
              choose_variant(settings, 0, oversample.variant_key(f"p{i}", 1))) for i in range(200)}
    assert any(a != b for a, b in draws)


def test_summary_and_load(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in ROWS.values()), encoding="utf-8")
    rows = oversample.load_split_rows(path)
    factors = oversample.repeat_factors(list(rows), RULES, rows)
    s = oversample.summary(list(rows), factors, rows)
    assert s["pairs_before"] == 4 and s["pairs_after"] == 7
    assert s["by_stream_after"] == {"real": 6, "synthetic": 1}


@pytest.mark.parametrize("section", [
    {"enabled": True, "rules": RULES},
    {"enabled": True, "split_manifest": "x", "rules": []},
    {"enabled": True, "split_manifest": "x", "rules": [{"factor": 2}]},
    {"enabled": True, "split_manifest": "x", "rules": [{"eval_stream": "real", "factor": 9}]},
    {"enabled": True, "split_manifest": "x", "rules": [{"eval_stream": "real", "factor": 2, "bogus": 1}]},
])
def test_validation_rejects_bad_sections(section):
    with pytest.raises(ValueError):
        oversample.validate_oversample(section)


def test_disabled_is_noop():
    oversample.validate_oversample({"enabled": False})
    oversample.validate_oversample(None)
