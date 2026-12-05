import numpy as np

from sarvam_lora_sft.causal_offset import apply_plan, shift_words
from sarvam_lora_sft.silence_v9 import (
    FRAME_S, POLICIES, Policy, build_plan, deadlines, gap_kind, unshift_tokens,
)

HI_ENDS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]


def test_deadlines_content_words_only_and_monotone():
    toks = ["The", "results", "of", "survey"]
    links = [[7], [2], [7], [3]]          # "The"/"of" wrongly linked late: must be ignored
    dl = deadlines(toks, links, HI_ENDS, lookahead=0, margin_s=0.25)
    assert dl == [0.75, 1.75, 1.75, 2.25]
    assert deadlines(toks, links, HI_ENDS, lookahead=1, margin_s=0.25)[1] == 2.25


def test_gap_kind():
    assert gap_kind("time.") == "sent" and gap_kind("ruins,") == "punct" and gap_kind("big") == "mid"


def _pair():
    toks = ["Hello,", "big", "wide", "world.", "Now", "go"]
    starts = [0.2, 0.9, 1.3, 1.7, 2.6, 3.0]
    ends = [0.7, 1.2, 1.6, 2.2, 2.9, 3.3]
    links = [[0], [1], [2], [7], [5], [6]]
    return toks, starts, ends, links


def test_plan_is_causal_capped_and_ends_after_hindi():
    toks, starts, ends, links = _pair()
    pol = Policy("t", lookahead=0, margin_s=0.25)
    r = build_plan(toks, starts, ends, links, HI_ENDS, hi_clip_s=4.2, en_audio_s=3.5, pol=pol)
    assert r["status"] == "ok"
    dl = deadlines(toks, links, HI_ENDS, 0, 0.25)
    for w, d in zip(r["words"], dl):
        assert w["start"] >= d - 1e-6                     # causal
    gaps = [b["start"] - a["end"] for a, b in zip(r["words"], r["words"][1:])]
    caps = [0.9, 0.3, 0.3, 0.9, 0.3]                      # punct, mid, mid, sent, mid
    for g, c, a, b in zip(gaps, caps, starts, starts[1:]):
        assert g <= max(c, 0) + FRAME_S + 1e-6 or g <= (b - a)  # never a hole beyond the cap
    assert r["duration_out"] >= 4.2 + 0.2 - 1e-6           # audio ends after the Hindi clip
    assert r["stats"]["early_tokens"] == 0


def test_overflow_goes_to_head_not_a_hole():
    toks = ["One", "two"]
    r = build_plan(toks, [0.1, 0.5], [0.4, 0.8], [[0], [7]], HI_ENDS, 4.0, 1.0,
                   Policy("t", 0, 0.25, cap_mid_s=0.3))
    assert r["stats"]["longest_pause_s"] <= 0.3 + 1e-6
    assert r["plan"]["head_frames"] > 0


def test_sentence_hold_absorbs_before_head():
    toks = ["Done.", "Next"]
    base = Policy("t", 0, 0.25)
    hold = Policy("h", 0, 0.25, sent_hold_s=3.0)
    a = build_plan(toks, [0.1, 0.5], [0.4, 0.8], [[0], [7]], HI_ENDS, 4.0, 1.0, base)
    b = build_plan(toks, [0.1, 0.5], [0.4, 0.8], [[0], [7]], HI_ENDS, 4.0, 1.0, hold)
    assert b["plan"]["head_frames"] < a["plan"]["head_frames"]


def test_plan_round_trip_with_apply_plan_and_shift_words():
    toks, starts, ends, links = _pair()
    r = build_plan(toks, starts, ends, links, HI_ENDS, 4.2, 3.5, POLICIES["tight"])
    sr = 24000
    y = np.ones(int(3.5 * sr), dtype=np.float32)
    out = apply_plan(y, sr, r["plan"])
    assert abs(len(out) / sr - r["duration_out"]) < 1 / sr + 1e-9
    shifted = shift_words([{"word": t, "start": s, "end": e} for t, s, e in zip(toks, starts, ends)], r["plan"])
    assert [w["start"] for w in shifted] == [w["start"] for w in r["words"]]
    s2, _ = unshift_tokens(r["words"], r["plan"])
    assert np.allclose(s2, starts, atol=1e-3)


def test_apply_plan_old_plans_unchanged_and_fades():
    sr = 24000
    y = np.ones(sr, dtype=np.float32)
    old = {"head_frames": 2, "insertions": [[0.5, 3]]}
    out = apply_plan(y, sr, old)
    assert len(out) == sr + 5 * 1920 and out.max() == 1.0 and float(out[2 * 1920 + 100]) == 1.0
    faded = apply_plan(y, sr, {**old, "fade_ms": 5, "tail_frames": 2})
    assert len(faded) == sr + 7 * 1920
    cut = 2 * 1920 + int(0.5 * sr)
    assert faded[cut - 1] < 0.05 and float(y[0]) == 1.0      # faded at the cut; input untouched


def test_drop_when_no_links():
    r = build_plan(["a"], [0.1], [0.2], [[]], HI_ENDS, 1.0, 0.5, POLICIES["safe"])
    assert r["status"] == "drop_no_links"


def test_punct_hold_absorbs_before_head():
    toks = ["Wait,", "town"]
    base = Policy("t", 0, 0.25)
    hold = Policy("h", 0, 0.25, punct_hold_s=3.0)
    a = build_plan(toks, [0.1, 0.5], [0.4, 0.8], [[0], [7]], HI_ENDS, 4.0, 1.0, base)
    b = build_plan(toks, [0.1, 0.5], [0.4, 0.8], [[0], [7]], HI_ENDS, 4.0, 1.0, hold)
    assert b["plan"]["head_frames"] < a["plan"]["head_frames"]
    assert b["stats"]["early_tokens"] == 0


def test_head_budget_fills_start_before_holds_and_stays_causal():
    toks = ["Wait,", "town"]
    pol = Policy("b", 0, 0.25, punct_hold_s=3.0, head_budget_s=2.0)
    r = build_plan(toks, [0.1, 0.5], [0.4, 0.8], [[0], [7]], HI_ENDS, 4.0, 1.0, pol)
    assert r["stats"]["early_tokens"] == 0
    assert abs(r["plan"]["head_frames"] * FRAME_S - 2.0) < FRAME_S   # start filled to the budget
    assert r["plan"]["insertions"]                                     # the rest went to the comma


# ---- v9 data-prep tweaks (2026-12-01) ----
from sarvam_lora_sft.silence_v9 import merge_punct_tokens  # noqa: E402


def test_merge_punct_tokens_closing_opening_and_links():
    toks = ["Hello", ",", "big", "-", "world", "(", "now", ")", "₹", "500"]
    starts = [0.0, 0.5, 0.6, 0.9, 1.0, 1.5, 1.6, 1.9, 2.0, 2.1]
    ends = [0.5, 0.55, 0.9, 0.95, 1.4, 1.55, 1.9, 1.95, 2.05, 2.5]
    links = [[0], [], [1], [], [2], [], [3], [4], [], [5]]
    t, s, e, lk = merge_punct_tokens(toks, starts, ends, links)
    assert t == ["Hello,", "big-", "world", "(now)", "₹500"]
    assert s == [0.0, 0.6, 1.0, 1.5, 2.0] and e == [0.55, 0.95, 1.4, 1.95, 2.5]
    assert lk == [[0], [1], [2], [3, 4], [5]]


def test_merge_punct_tokens_no_punct_is_identity_and_leading_punct_joins_next():
    toks, starts, ends, links = _pair()
    assert merge_punct_tokens(toks, starts, ends, links) == (toks, starts, ends, links)
    t, s, e, _ = merge_punct_tokens(["\"", "Yes", "\""], [0.0, 0.1, 0.5], [0.05, 0.5, 0.55], [[], [0], []])
    assert t == ["\"Yes\""] and s == [0.0] and e == [0.55]


def test_source_tail_cap_trims_hindi_clip_and_records_source_end():
    toks, starts, ends, links = _pair()
    pol = Policy("t", lookahead=1, margin_s=0.25, source_tail_cap_s=1.0)
    long_tail = build_plan(toks, starts, ends, links, HI_ENDS, 8.0, 3.4, pol)   # last word 4.0, clip 8.0
    assert long_tail["plan"]["source_end_s"] == 5.0 and long_tail["stats"]["source_trimmed"]
    # the tail now pads only to the trimmed clip (5.0 + 0.2 s), not to 8.2 s; words are unchanged
    assert long_tail["duration_out"] < 5.2 + 1.0 + FRAME_S
    uncapped = build_plan(toks, starts, ends, links, HI_ENDS, 8.0, 3.4, Policy("t", lookahead=1, margin_s=0.25))
    assert uncapped["duration_out"] >= 8.2 and long_tail["words"] == uncapped["words"]
    short_tail = build_plan(toks, starts, ends, links, HI_ENDS, 4.6, 3.4, pol)
    assert "source_end_s" not in short_tail["plan"] and not short_tail["stats"]["source_trimmed"]
    no_cap = build_plan(toks, starts, ends, links, HI_ENDS, 8.0, 3.4, POLICIES["tight"])
    assert "source_end_s" not in no_cap["plan"]


def test_v9_policy_is_tight_plus_start_budget():
    p = POLICIES["v9"]
    assert (p.lookahead, p.margin_s, p.head_budget_s, p.sent_hold_s, p.punct_hold_s, p.source_tail_cap_s) == (
        1, 0.25, 4.0, 3.0, 3.0, 1.0)


def test_load_source_waveform_cuts_at_source_end(tmp_path):
    import soundfile as sf
    from types import SimpleNamespace

    from sarvam_lora_sft.data import load_source_waveform

    wav = tmp_path / "hi.wav"
    sf.write(str(wav), np.zeros(24000 * 3, dtype=np.float32), 24000, subtype="FLOAT")
    cut = SimpleNamespace(source_audio=wav, target_plan={"head_frames": 0, "insertions": [], "source_end_s": 1.5})
    assert load_source_waveform(cut).shape[-1] == 36000
    whole = SimpleNamespace(source_audio=wav, target_plan=None)
    assert load_source_waveform(whole).shape[-1] == 72000
    beyond = SimpleNamespace(source_audio=wav, target_plan={"head_frames": 0, "insertions": [], "source_end_s": 9.0})
    assert load_source_waveform(beyond).shape[-1] == 72000


def test_manifest_plan_source_end_validation():
    import pytest

    from sarvam_lora_sft.manifest import ManifestValidationError, _parse_plan

    assert _parse_plan({"head_frames": 1, "insertions": [], "source_end_s": 2.5})["source_end_s"] == 2.5
    for bad in (0, -1, "2", True, float("nan")):
        with pytest.raises(ManifestValidationError):
            _parse_plan({"head_frames": 1, "insertions": [], "source_end_s": bad})


def test_cache_digest_changes_with_source_end_only_when_present():
    from types import SimpleNamespace

    from sarvam_lora_sft.trainer import _word_times_digest

    words = [SimpleNamespace(start=0.1, end=0.4, text="hi")]
    base = {"head_frames": 2, "insertions": [], "tail_frames": 3, "fade_ms": 5.0}
    d0 = _word_times_digest(SimpleNamespace(target_words=words, target_plan=base))
    d1 = _word_times_digest(SimpleNamespace(target_words=words, target_plan={**base, "source_end_s": 3.0}))
    assert d0 != d1
