"""P4 / L1 reward unit tests (SPEC 7): hand-built cases. Also run on the cluster by 02_smoke.sh."""
import math

import pytest

pytest.importorskip("sacrebleu")

from rl.advantages import select_groups  # noqa: E402
from rl.clipprep import shift_clip  # noqa: E402
from rl.rewards import score_rollout  # noqa: E402


def clip(en="the meeting is not on monday", n_neg=1, ents=None):
    # 2 Hindi units: [0, 3) s and [4, 7) s; checkpoints tau = 4.0 and 8.0
    hi = [dict(w=w, start=s, end=s + 0.8) for w, s in
          [("बैठक", 0.0), ("सोमवार", 1.0), ("को", 2.0), ("नहीं", 4.0), ("है", 5.0), ("अब", 6.2)]]
    toks = en.split()
    return dict(id="x", duration=7.5, en_text=en, tokens=toks, hi_words=hi, units=[[0, 1, 2], [3, 4, 5]],
                unit_ends=[2.8, 7.0], checkpoints=[3.8, 8.0], deadlines=[1.0 + 0.5 * i for i in range(len(toks))],
                unit_neg=[0, n_neg], n_neg=n_neg, has_negation=n_neg > 0, entities=ents or [], prepend_s=0.0)


def words(text, t0, dt=0.4):
    return [[w, t0 + i * dt] for i, w in enumerate(text.split())]


def test_on_time_beats_late():
    c = clip()
    on = score_rollout(c, words("the meeting is not on monday", 1.2))
    late = score_rollout(c, words("the meeting is not on monday", 5.0))
    r1_on = [v for _, v in on["terms"]["R1"] if v is not None]
    r1_late = [v for _, v in late["terms"]["R1"] if v is not None]
    assert sum(r1_on) > sum(r1_late)
    assert on["terms"]["R4"][0][1] == pytest.approx(late["terms"]["R4"][0][1])     # same final text
    assert on["terms"]["R5"][0][1] >= late["terms"]["R5"][0][1]


def test_dropped_and_added_negation():
    c = clip()
    ok = score_rollout(c, words("the meeting is not on monday", 1.0))
    dropped = score_rollout(c, words("the meeting is on monday", 1.0))
    assert ok["terms"]["R2"][-1][1] == 0 and dropped["terms"]["R2"][-1][1] == -1
    c0 = clip(en="the meeting is on monday", n_neg=0)
    added = score_rollout(c0, words("the meeting is not on monday", 1.0))
    assert len(added["terms"]["R2"]) == 1                     # no negated unit: final term only
    assert added["terms"]["R2"][0] == (math.inf, -1)


def test_truncated_output_length_guard_and_gate():
    c = clip()
    full = score_rollout(c, words("the meeting is not on monday", 1.0), q_thres=0.3)
    trunc = score_rollout(c, words("the", 1.0), q_thres=0.3)
    assert trunc["guards"] <= -2.0 and "length" in trunc["metrics"]["guard_why"]
    assert trunc["terms"]["R5"][0][1] == -8.0 and trunc["metrics"]["gated"]
    assert full["guards"] == 0.0 and not full["metrics"]["gated"]


def test_entity_number_forms():
    ents = [dict(tok=1, kind="number", value="25000", deadline=1.5)]
    c = clip(en="pay 25,000 rupees now", n_neg=0, ents=ents)
    for hyp in ("pay 25,000 rupees now", "pay 25k rupees now", "pay twenty five thousand rupees now"):
        r = score_rollout(c, words(hyp, 1.0))
        assert r["terms"]["R3"][-1][1] == 1.0, hyp
    miss = score_rollout(c, words("pay 2500 rupees now", 1.0))
    assert miss["terms"]["R3"][-1][1] == 0.0


def test_noise_prepend_pre_speech():
    c = shift_clip(clip(), 3.0)                         # first Hindi word now starts at 3.0 s
    talky = score_rollout(c, words("um okay the meeting is not on monday", 0.5))
    quiet = score_rollout(c, words("the meeting is not on monday", 4.0))
    assert talky["terms"]["pre"][0][1] < 0 and quiet["terms"]["pre"][0][1] == 0.0
    assert talky["terms"]["pre"][0][0] == pytest.approx(3.8 + 3.0)


def test_empty_prefix_skips_r1():
    c = clip()
    c["deadlines"] = [5.0 + 0.2 * i for i in range(len(c["tokens"]))]    # nothing due by tau_0 = 3.8
    r = score_rollout(c, words("the meeting is not on monday", 6.0))
    assert r["terms"]["R1"][0][1] is None and r["terms"]["R1"][1][1] is not None


def test_flat_group_dropped():
    c = clip()
    same = [score_rollout(c, words("the meeting is not on monday", 1.0)) for _ in range(4)]
    diff = [score_rollout(c, words("the meeting is not on monday", 1.0 + i)) for i in range(4)]
    kept, st = select_groups([same, diff])
    assert kept == [1] and st["groups_flat"] == 1


def test_repetition_and_pause_guards():
    c = clip()
    rep = score_rollout(c, words("the meeting is is is is is is not on monday", 1.0))
    assert "repetition" in rep["metrics"]["guard_why"]
    w = words("the meeting is not on monday", 0.5)
    w[3][1] = 5.0
    for x in w[4:]:
        x[1] += 4.0
    gap = score_rollout(c, w)
    assert gap["metrics"]["guard_why"].get("pause") == 1
