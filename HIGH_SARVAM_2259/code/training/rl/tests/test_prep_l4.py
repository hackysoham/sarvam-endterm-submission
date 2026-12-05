"""L4: per-clip prep on 60 real manifest rows (aligner mocked) + hand-built unit cases."""
import json
from pathlib import Path

import pytest

from rl import clipprep as cp
from rl.textnorm import canonicalize_numbers, english_negations, norm, norm_words, number_values

FIX = Path(__file__).parent / "fixtures"


def rows():
    rl = [json.loads(l) for l in open(FIX / "rl_60.jsonl", encoding="utf-8")]
    main = {json.loads(l)["id"]: json.loads(l) for l in open(FIX / "main_60.jsonl", encoding="utf-8")}
    return rl, main


def mock_links(tokens, n_hi):
    """Proportional diagonal alignment; every 5th token unlinked (like real coverage gaps)."""
    n = len(tokens)
    return [[] if i % 5 == 4 else [min(n_hi - 1, int(i * n_hi / max(1, n)))] for i in range(n)]


@pytest.fixture(scope="module")
def clips():
    rl, main = rows()
    out = []
    for r in rl:
        m = main[r["id"]]
        toks = r["part_b"]["en_text"].split()
        out.append(cp.build_clip(r, m, mock_links(toks, len(m["hi_words"])), None, "x.wav"))
    return out


def test_units_partition_and_sizes(clips):
    for c in clips:
        flat = [i for u in c["units"] for i in u]
        assert flat == list(range(len(c["hi_words"]))), c["id"]
        assert all(len(u) <= cp.MAX_UNIT_WORDS for u in c["units"])
        if len(c["hi_words"]) >= cp.MIN_UNIT_WORDS and len(c["units"]) > 1:
            # only pieces produced by a long-unit split may be short
            assert sum(len(u) < cp.MIN_UNIT_WORDS for u in c["units"]) <= len(c["units"]) // 2


def test_checkpoints_and_deadlines(clips):
    for c in clips:
        assert c["checkpoints"] == pytest.approx([e + 1.0 for e in c["unit_ends"]])
        assert all(a < b for a, b in zip(c["checkpoints"], c["checkpoints"][1:]))
        d = c["deadlines"]
        assert len(d) == len(c["tokens"])
        assert all(a <= b + 1e-9 for a, b in zip(d, d[1:])), "deadlines must be non-decreasing"
        first_end = c["hi_words"][0]["end"]
        assert d[0] >= first_end + 0.25 - 1e-6
        assert d[-1] <= c["hi_words"][-1]["end"] + 0.25 + 1e-6


def test_negation_counts_on_real_rows(clips):
    with_neg = [c for c in clips if c["has_negation"]]
    assert len(with_neg) >= 5
    for c in clips:
        assert sum(c["unit_neg"]) == c["n_neg"]


def test_noise_shift(clips):
    c = clips[0]
    s = cp.shift_clip(c, 2.5)
    assert s["hi_words"][0]["start"] == pytest.approx(c["hi_words"][0]["start"] + 2.5)
    assert s["checkpoints"] == pytest.approx([x + 2.5 for x in c["checkpoints"]])
    assert s["deadlines"] == pytest.approx([x + 2.5 for x in c["deadlines"]])
    assert s["duration"] == pytest.approx(c["duration"] + 2.5)
    assert c["prepend_s"] == 0 and s["prepend_s"] == 2.5
    assert cp.shift_clip(c, 0) is c


def hw(words, gap_after=()):
    t, out = 0.0, []
    for i, w in enumerate(words):
        out.append(dict(w=w, start=round(t, 2), end=round(t + 0.3, 2)))
        t += 0.3 + (0.5 if i in gap_after else 0.05)
    return out


def test_pause_units_rules():
    # gap split, then the short first unit (2 words) merges into the next
    u = cp.pause_units(hw(["a", "b", "c", "d", "e", "f", "g"], gap_after={1}))
    assert u == [[0, 1, 2, 3, 4, 5, 6]]
    # 20 words, no gaps: split at the last conjunction before word 15
    words = [f"w{i}" for i in range(20)]
    words[9] = "और"
    u = cp.pause_units(hw(words))
    assert u[0] == list(range(9)) and u[1][0] == 9
    # auxiliary: boundary after it
    words = [f"w{i}" for i in range(20)]
    words[11] = "है"
    u = cp.pause_units(hw(words))
    assert u[0] == list(range(12))
    # no boundary: middle
    u = cp.pause_units(hw([f"w{i}" for i in range(20)]))
    assert [len(x) for x in u] == [10, 10]


def test_hindi_negation_rules():
    f = cp.hindi_negation_flags
    assert f(["मैं", "नहीं", "जाऊंगा"]) == [False, True, False]
    assert sum(f(["यह", "ठीक", "है", "ना"])) == 0                  # tag ना
    assert sum(f(["क्यों", "न", "चलें"])) == 0                     # क्यों न
    assert sum(f(["जल्दी", "करो", "नहीं", "तो", "देर"])) == 0       # नहीं तो
    assert sum(f(["न", "केवल", "वह"])) == 0                       # न केवल
    assert sum(f(["यू", "नो", "मैं"])) == 0                        # यू नो
    assert sum(f(["मत", "जाओ", "ना"])) == 1                       # मत counts; ना after an imperative is a tag
    assert sum(f(["वह", "ना", "कहे", "तो"])) == 1                  # non-tag ना counts
    assert sum(f(["वह", "नहीं,", "आया"])) == 1                     # punctuation stripped


def test_numbers_and_norm():
    assert canonicalize_numbers("twenty-five thousand") == "25000"
    assert number_values("He paid 25,000 rupees") == ["25000"]
    assert number_values("He paid 25k rupees") == ["25000"]
    assert number_values("twenty five thousand", convert_small=True) == ["25000"]
    assert number_values("five lakh") == ["500000"]
    assert norm("It costs 2.5 crore, OK?") == "it costs 25000000 ok"
    assert norm("Version 2.5 is out.") == "version 2.5 is out"
    ents = cp.number_entities("He sold 25,000 shares and twenty five thousand more, then 3 left".split())
    assert [(e["tok"], e["value"]) for e in ents] == [(2, "25000"), (5, "25000"), (10, "3")]
    assert cp.number_entities("one of them".split()) == []


def test_english_negations():
    n = lambda s: english_negations(norm_words(s))  # noqa: E731
    assert n("I do not know") == 1
    assert n("I don't know and I can't say") == 2
    assert n("Tell me whether he comes or not") == 0
    assert n("Status not set yet") == 0
    assert n("Call no. 5 now") == 0
    assert n("No, never, nobody") == 3


def test_entity_refs_deadlines():
    toks = "Modi met Biden in Delhi with 500 people".split()
    dl = [1.0 + 0.1 * i for i in range(len(toks))]
    ents = cp.entity_refs(toks, [[0, "modi"], [2, "biden"], [4, "delhi"]], dl)
    assert [(e["tok"], e["kind"], e["value"]) for e in ents] == [(0, "name", "modi"), (2, "name", "biden"),
                                                                  (4, "name", "delhi"), (6, "number", "500")]
    assert ents[-1]["deadline"] == pytest.approx(dl[6])
    words, nums = cp.hyp_entity_values("modi and biden met five hundred people".split())
    assert "biden" in words and "500" in nums
