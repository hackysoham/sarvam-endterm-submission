"""Part A hours accounting, as the problem statement defines it.

- Real recordings: the union of the source-file intervals used. Overlapping or
  repeated cuts of the same recording count once.
- Synthetic audio: every distinct generated file counts in full.
`source` may be one segment or a list of segments (a clip joining several intervals).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

CAP_HOURS = 200.0


def _segments(rec: dict[str, Any]) -> list[dict[str, Any]]:
    src = rec.get("source")
    if isinstance(src, list):
        return [s for s in src if isinstance(s, dict)]
    return [src] if isinstance(src, dict) else []


def _union_length(intervals: list[tuple[float, float]]) -> float:
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def count_hours(records: Iterable[dict[str, Any]]) -> dict[str, float]:
    """Return {"real_h", "synthetic_h", "total_h"} under the PS counting rules."""
    real: dict[str, list[tuple[float, float]]] = defaultdict(list)
    synth: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for rec in records:
        for seg in _segments(rec):
            try:
                start, end = float(seg["start"]), float(seg["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if end <= start:
                continue
            key = str(seg.get("source_file") or rec.get("audio") or rec.get("id"))
            (synth if seg.get("synthetic") else real)[key].append((start, end))
    real_s = sum(_union_length(v) for v in real.values())
    # A distinct generated file counts in full; cuts of it count via their union.
    synth_s = sum(_union_length(v) for v in synth.values())
    return {
        "real_h": round(real_s / 3600, 4),
        "synthetic_h": round(synth_s / 3600, 4),
        "total_h": round((real_s + synth_s) / 3600, 4),
    }
