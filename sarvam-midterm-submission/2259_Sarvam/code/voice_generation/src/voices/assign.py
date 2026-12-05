"""Balanced, deterministic sentence-to-voice pairing."""
from __future__ import annotations

import collections
import random
from typing import Any, Sequence

from .bank import Reference
from ..text.sources.base import Sentence


def assign_voices(
    sentences: Sequence[Sentence | dict],
    refs: Sequence[Reference],
    per_sentence: int = 1,
    balance_by: str = "speaker",
    seed: int = 0,
) -> list[tuple[Any, Reference]]:
    """Deterministic, balanced pairing of sentences to voices.
    
    Balances across groups (defaulting to speaker/person, or native_language)
    and alternates clips of the same speaker so no voice dominates the dataset.
    """
    if not refs:
        raise ValueError("Cannot assign voices: reference voice bank is empty")
    if not sentences:
        return []

    # Group references by balance key (speaker or attribute)
    groups: dict[str, list[Reference]] = collections.defaultdict(list)
    for r in sorted(refs, key=lambda x: x.id):
        key = getattr(r, balance_by, "") or "unknown"
        groups[key].append(r)

    keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)
    for g in groups.values():
        rng.shuffle(g)

    pairs: list[tuple[Any, Reference]] = []
    for i, s in enumerate(sentences):
        chosen: list[Reference] = []
        k = 0
        while len(chosen) < min(per_sentence, len(refs)) and k < 10 * len(refs):
            grp_key = keys[(i + k) % len(keys)]
            grp = groups[grp_key]
            voice = grp[((i // len(keys)) + k // len(keys)) % len(grp)]
            if voice.id not in {v.id for v in chosen}:
                chosen.append(voice)
            k += 1
        for v in chosen:
            pairs.append((s, v))

    return pairs
