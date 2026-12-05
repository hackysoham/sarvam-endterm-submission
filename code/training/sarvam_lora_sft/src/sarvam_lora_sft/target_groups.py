"""v9: several English targets per Hindi clip (en_text + 1-3 en_alt), each Hindi clip counted ONCE.

Pairs are grouped by (part_a_record_id, oversample copy). Every epoch each group contributes exactly
one of its variants, chosen by a seeded hash of (seed, epoch, record id, copy): uniform over the
group, deterministic, and different between epochs, so a clip with 3 alternatives is not seen 3-4x
as often as a clip with one. With grouping off every pair is active (unchanged behaviour).

Config: data.group_targets: {enabled: true}
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Sequence


def build_groups(record_ids: Sequence[str], copies: Sequence[int]) -> list[tuple[tuple[str, int], list[int]]]:
    groups: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, (rid, copy) in enumerate(zip(record_ids, copies)):
        groups[(rid, int(copy))].append(index)
    return sorted(groups.items())


def active_indices(groups, seed: int, epoch: int) -> list[int]:
    out = []
    for (rid, copy), members in groups:
        if len(members) == 1:
            out.append(members[0])
            continue
        h = hashlib.sha256(f"{seed}\0group\0{epoch}\0{rid}\0{copy}".encode("utf-8")).digest()
        out.append(members[int.from_bytes(h[:8], "little") % len(members)])
    return out


def summary(groups) -> dict:
    sizes = [len(m) for _, m in groups]
    hist: dict[int, int] = {}
    for s in sizes:
        hist[s] = hist.get(s, 0) + 1
    return {"groups": len(groups), "pairs": sum(sizes), "variants_per_group": dict(sorted(hist.items()))}
