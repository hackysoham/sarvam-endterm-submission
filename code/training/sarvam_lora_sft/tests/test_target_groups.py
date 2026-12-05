from collections import Counter

from sarvam_lora_sft.target_groups import active_indices, build_groups, summary


def test_one_variant_per_clip_per_epoch_and_uniform_over_epochs():
    # clip A: en_text + 2 alts; clip B: only en_text; clip C: en_text + 1 alt
    rids = ["A", "A", "A", "B", "C", "C"]
    groups = build_groups(rids, [0] * len(rids))
    assert summary(groups) == {"groups": 3, "pairs": 6, "variants_per_group": {1: 1, 2: 1, 3: 1}}
    seen_a = Counter()
    for epoch in range(300):
        act = active_indices(groups, seed=7, epoch=epoch)
        assert len(act) == 3                                   # each clip exactly once
        assert sorted(rids[i] for i in act) == ["A", "B", "C"]
        seen_a[[i for i in act if rids[i] == "A"][0]] += 1
    assert set(seen_a) == {0, 1, 2} and min(seen_a.values()) > 60   # all variants used, roughly uniform


def test_deterministic_and_oversample_copies_are_separate_groups():
    rids = ["A", "A", "A", "A"]
    copies = [0, 0, 1, 1]                                    # clip A oversampled x2, 2 variants each
    groups = build_groups(rids, copies)
    assert len(groups) == 2
    assert active_indices(groups, 1, 5) == active_indices(groups, 1, 5)
    assert len(active_indices(groups, 1, 5)) == 2
