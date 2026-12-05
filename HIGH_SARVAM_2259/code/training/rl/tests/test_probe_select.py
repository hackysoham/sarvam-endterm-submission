"""L-tests for probe decisions (SPEC 8) and selection (SPEC 11 + safety item 4) on synthetic data."""
import copy

import numpy as np
import pytest

pytest.importorskip("sacrebleu")
pytest.importorskip("scipy")

from rl import probe, select  # noqa: E402
from rl.rewards import score_rollout  # noqa: E402
from test_rewards_p4 import clip as make_clip, words  # noqa: E402


def groups(n=12, seed=0, spread=1.5):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        c = make_clip()
        c["id"] = f"c{i}"
        rs = []
        for j in range(8):
            t0 = 1.0 + rng.uniform(0, spread)
            hyp = "the meeting is not on monday" if rng.random() > 0.2 else "the meeting is on monday"
            rs.append(dict(clip=c, words=words(hyp, t0)))
        g = dict(clip=c, noise=None, rollouts=rs, greedy=dict(clip=c, words=words("the meeting is not on monday", 2.0)))
        out.append(g)
    probe.score(out, beta=1)
    probe.score(out, beta=2, key="r1b2")
    probe.score(out, beta=1, key="r1b1")
    return out


def test_decide_rules_and_go():
    res = probe.decide(groups(), None, 0.8, reprobe=None)
    d, ev = res["decisions"], res["evidence"]
    assert d["G"] in (4, 6) and d["beta_r1"] in (1, 2) and 0 <= d["q_thres"] <= 1
    assert ev["weights"]["n_grid"] == 243
    assert d["go"] is True and set(d["weights"]) == {"R1", "R2", "R3", "R4", "R5", "pre"}
    assert ev["weights"]["picked"]["objective"] < ev["weights"]["greedy"]["objective"]


def test_no_go_when_nothing_beats_greedy():
    gs = groups(spread=0.0)
    for g in gs:            # greedy already earliest and perfect -> nothing feasible beats it
        g["greedy"] = dict(clip=g["clip"], words=words("the meeting is not on monday", 0.0))
    probe.score(gs, beta=1)
    probe.score(gs, beta=2, key="r1b2")
    res = probe.decide(gs, None, 0.8)
    assert res["decisions"]["go"] is False


def test_temp_text_rule_reprobes_when_r1_flat():
    gs = groups(spread=0.0)
    for g in gs:
        for r in g["rollouts"]:
            r["words"] = words("the meeting is not on monday", 1.0)
    probe.score(gs, beta=1)
    probe.score(gs, beta=2, key="r1b2")
    calls = []

    def reprobe(tt):
        calls.append(tt)
        return groups(seed=len(calls))
    res = probe.decide(gs, None, 0.8, reprobe=reprobe)
    assert calls == [pytest.approx(0.9)] and res["decisions"]["temp_text"] == pytest.approx(0.9)


def row(name, **kw):
    base = dict(name=name, chrf=60.0, flip_rate=0.10, entity_recall=0.60, utmos=3.9, n_noise=40,
                noise_only_with_words=2, l3_s=2.0, end_offset_s=2.5, first_word_s=5.0,
                audio_end_offset_s=2.6, audio_first_s=5.1, dev_abort=None)
    base.update(kw)
    return base


def test_selection_rule_and_audio_flag():
    ref = row("v2_best", l3_s=2.8, end_offset_s=2.8, audio_end_offset_s=2.9)
    a = row("a", l3_s=2.0, end_offset_s=2.0, audio_end_offset_s=2.85)     # text gain .8, audio gain .05 -> flagged
    b = row("b", l3_s=2.2, end_offset_s=2.3, audio_end_offset_s=2.4)      # agrees
    c = row("c", l3_s=1.0, chrf=59.0)                                     # infeasible (chrF - 1.0)
    d = row("d", l3_s=1.5, flip_rate=0.11)                                # infeasible (flips)
    ranked = select.rank([a, b, c, d], ref)
    assert [e["name"] for e in ranked[:2]] == ["b", "a"]                  # agreeing preferred over lower lag
    assert ranked[1]["timing_agreement"]["flag"] is True
    assert {e["name"] for e in ranked if not e["feasible"]} == {"c", "d"}
