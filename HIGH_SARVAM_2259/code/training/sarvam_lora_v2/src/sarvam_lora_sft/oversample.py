"""Seeded, label-driven oversampling of training pairs (v8).

Each pair gets an integer repeat factor from the team split file (splits/train.jsonl),
using only fields the split already carries (eval_stream, duration, challenge_tags):
no guessed labels. A pair matching several rules gets the LARGEST factor (never the
product). Copies k >= 1 of a pair draw their own augmentation variant
(``variant_key``), so a repeated clip is usually heard with different noise.

Config (data.oversample):
    enabled: true
    split_manifest: path to splits/train.jsonl
    rules:
      - {eval_stream: real, min_duration: 20, factor: 2}
      - {eval_stream: real, tag: is_challenge_numbers, factor: 2}
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

RULE_KEYS = {"eval_stream", "min_duration", "max_duration", "tag", "factor"}
MAX_FACTOR = 4


def validate_oversample(section: Mapping[str, Any] | None) -> None:
    if not section or not section.get("enabled"):
        return
    if not section.get("split_manifest"):
        raise ValueError("data.oversample.split_manifest is required when enabled")
    rules = section.get("rules")
    if not isinstance(rules, list) or not rules:
        raise ValueError("data.oversample.rules must be a non-empty list")
    for index, rule in enumerate(rules):
        if not isinstance(rule, Mapping):
            raise ValueError(f"data.oversample.rules[{index}] must be a mapping")
        extra = sorted(set(rule) - RULE_KEYS)
        if extra:
            raise ValueError(f"data.oversample.rules[{index}] unsupported key(s): {', '.join(extra)}")
        factor = rule.get("factor")
        if isinstance(factor, bool) or not isinstance(factor, int) or not 1 <= factor <= MAX_FACTOR:
            raise ValueError(f"data.oversample.rules[{index}].factor must be an integer 1..{MAX_FACTOR}")
        if set(rule) == {"factor"}:
            raise ValueError(f"data.oversample.rules[{index}] needs at least one condition")


def _matches(rule: Mapping[str, Any], row: Mapping[str, Any]) -> bool:
    if "eval_stream" in rule and row.get("eval_stream") != rule["eval_stream"]:
        return False
    duration = float(row.get("duration") or 0.0)
    if "min_duration" in rule and duration < float(rule["min_duration"]):
        return False
    if "max_duration" in rule and duration >= float(rule["max_duration"]):
        return False
    if "tag" in rule and not (row.get("challenge_tags") or {}).get(rule["tag"]):
        return False
    return True


def load_split_rows(path: str | Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with open(Path(path).expanduser(), encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[str(row["id"])] = row
    return rows


def repeat_factors(
    pair_ids: Sequence[str],
    rules: Sequence[Mapping[str, Any]],
    split_rows: Mapping[str, Mapping[str, Any]],
) -> list[int]:
    """Factor per pair (1 when the pair is not in the split or no rule matches)."""
    factors = []
    for pair_id in pair_ids:
        row = split_rows.get(pair_id)
        factor = 1
        if row is not None:
            for rule in rules:
                if _matches(rule, row):
                    factor = max(factor, int(rule["factor"]))
        factors.append(factor)
    return factors


def expand(items: Sequence[Any], factors: Sequence[int]) -> tuple[list[Any], list[int]]:
    """Repeat each item ``factor`` times; returns (items, copy_index per item)."""
    if len(items) != len(factors):
        raise ValueError("items and factors differ in length")
    out: list[Any] = []
    copies: list[int] = []
    for item, factor in zip(items, factors):
        for copy in range(int(factor)):
            out.append(item)
            copies.append(copy)
    return out, copies


def variant_key(pair_id: str, copy: int) -> str:
    """Augmentation hash key: copy 0 keeps the original key (identical to no oversampling)."""
    return pair_id if copy == 0 else f"{pair_id}#copy{copy}"


def summary(pair_ids: Sequence[str], factors: Sequence[int], split_rows: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    by_stream: Counter[str] = Counter()
    by_stream_after: Counter[str] = Counter()
    for pair_id, factor in zip(pair_ids, factors):
        stream = str((split_rows.get(pair_id) or {}).get("eval_stream", "unknown"))
        by_stream[stream] += 1
        by_stream_after[stream] += factor
    return {
        "pairs_before": len(pair_ids),
        "pairs_after": int(sum(factors)),
        "repeated_pairs": sum(1 for f in factors if f > 1),
        "missing_from_split": sum(1 for p in pair_ids if p not in split_rows),
        "factor_histogram": dict(sorted(Counter(factors).items())),
        "by_stream_before": dict(by_stream),
        "by_stream_after": dict(by_stream_after),
    }
