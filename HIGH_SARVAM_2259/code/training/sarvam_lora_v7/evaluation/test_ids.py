"""Test-ID handling for run_eval.py (standard library only).

``--test-ids FILE`` restricts the evaluation to those record IDs, in the file's
order. FILE is either a .jsonl whose rows carry ``"id"`` (e.g. the team split's
``splits/test_real.jsonl`` as is) or plain text with one ID per line.
``--disjoint-from FILE ...`` aborts the run if any test ID also appears in one
of those files (train / validation manifests): test numbers must come from
clips the model never trained on or was tuned on.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def load_ids(path: str | Path) -> list[str]:
    path = Path(path)
    ids: list[str] = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                ids.append(str(json.loads(line)["id"]))
            else:
                ids.append(line)
    if not ids:
        raise ValueError(f"no IDs in {path}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate IDs in {path}")
    return ids


def ids_sha256(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def assert_disjoint(test_ids: list[str], others: dict[str, str | Path]) -> None:
    """Raise if a test ID is also in a train / validation file."""
    test = set(test_ids)
    for name, path in others.items():
        overlap = test & set(load_ids(path))
        if overlap:
            sample = sorted(overlap)[:5]
            raise SystemExit(
                f"TEST/{name} OVERLAP: {len(overlap)} test IDs also appear in {path} "
                f"(e.g. {sample}). Test numbers must come from unseen clips."
            )
