"""File-based text source supporting .txt, .csv, and .jsonl files."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Iterator

from .base import Sentence, TextSource

# Key separator in a plain string: ';' when present, else ',' but never a comma inside a number
# ("1,50,000" stays one key). '|' is not a separator: it joins alternative spellings of one key.
_NUM_SAFE_COMMA = re.compile(r"(?<!\d),|,(?!\d)")


def _split_keys(raw: str) -> list[str]:
    parts = raw.split(";") if ";" in raw else _NUM_SAFE_COMMA.split(raw)
    return [k.strip("'\" ") for k in parts if k.strip("'\" ")]


def _clean_keys(keys) -> list[str]:
    """Keys as a list of non-empty strings (null -> [], numbers -> their text, nested lists flattened)."""
    if keys is None:
        return []
    if isinstance(keys, str):
        return _split_keys(keys)
    out: list[str] = []
    for k in keys if isinstance(keys, (list, tuple)) else [keys]:
        if isinstance(k, (list, tuple)):
            out.extend(_clean_keys(k))
        elif k is not None and str(k).strip():
            out.append(str(k).strip())
    return out


class FileTextSource(TextSource):
    """Loads sentences from a .txt, .csv, or .jsonl file."""

    def __init__(self, path: str | Path, default_corpus: str = "file"):
        self.path = Path(path)
        self.default_corpus = default_corpus
        if not self.path.exists():
            raise FileNotFoundError(f"Sentence source file not found: {self.path}")

    def sentences(self) -> Iterator[Sentence]:
        suffix = self.path.suffix.lower()
        if suffix == ".jsonl":
            yield from self._read_jsonl()
        elif suffix == ".csv":
            yield from self._read_csv()
        elif suffix in (".txt", ""):
            yield from self._read_txt()
        else:
            raise ValueError(f"Unsupported sentence file format: {suffix} (expected .jsonl, .csv, or .txt)")

    def _read_jsonl(self) -> Iterator[Sentence]:
        with open(self.path, "r", encoding="utf-8-sig") as f:
            for idx, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                sid = str(data.get("id") or f"s-{idx:05d}")
                text = str(data.get("text") or "").strip()  # null text -> "" (was the string "None")
                keys = _clean_keys(data.get("keys"))
                category = str(data.get("category") or "plain")
                corpus = str(data.get("corpus") or self.default_corpus)
                yield Sentence(id=sid, text=text, keys=keys, category=category, corpus=corpus)

    def _read_csv(self) -> Iterator[Sentence]:
        with open(self.path, "r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader, 1):
                sid = str(row.get("id") or f"s-{idx:05d}")
                text = str(row.get("text") or "").strip()
                raw_keys = (row.get("keys") or "").strip()  # short rows give None, not ""
                if raw_keys.startswith("[") and raw_keys.endswith("]"):
                    try:
                        keys = _clean_keys(json.loads(raw_keys))
                    except json.JSONDecodeError:
                        keys = _split_keys(raw_keys[1:-1])
                else:
                    keys = _split_keys(raw_keys)
                category = str(row.get("category") or "plain")
                corpus = str(row.get("corpus") or self.default_corpus)
                yield Sentence(id=sid, text=text, keys=keys, category=category, corpus=corpus)

    def _read_txt(self) -> Iterator[Sentence]:
        with open(self.path, "r", encoding="utf-8-sig") as f:
            for idx, line in enumerate(f, 1):
                text = line.strip()
                if not text:
                    continue
                yield Sentence(
                    id=f"s-{idx:05d}",
                    text=text,
                    keys=[],
                    category="plain",
                    corpus=self.default_corpus,
                )
