#!/usr/bin/env python3
"""Build the final combined Part A manifest from the three corpora.

This is the exact script used to produce the submitted `dataset/manifest.jsonl`.

Inputs (paths overridable via CLI flags):
  --scraped   manifest of the scraped corpus (29,190 records, 109.933 h)
  --manual    manifest of the manually collected corpus (312 records, 2.979 h)
  --cloned    manifest of the voice-cloned corpus (12,369 records, 95.053 h)
  --speaker-map  JSON produced by build_speaker_map.py (Shrutilipi uids -> speaker)

Behaviour
---------
1. All records are emitted in a single JSONL, in the order
   scraped -> manual -> cloned.
2. `audio` and `source.source_file` are rewritten so that every path resolves
   against the single Hugging Face repository root:
       scraped -> source_audio/...        (unchanged)
       manual  -> manual/audio/...
       cloned  -> cloned/audio/...
3. The cloned corpus is trimmed using the same quality-priority rule that
   produced the earlier 85 h variant: keep every high-quality clip and cut
   only into the `fallback:curated-rules` bucket, until the combined total
   fits the 200 h Part A cap.
4. Records with an empty `speaker_id` are filled:
       shrutilipi_hindi -> real speaker derived from the source recording id
       fleurs_hindi     -> "fleurs_hindi:unknown" (upstream has no speaker id)

The output is deterministic: no randomness, no timestamps.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

# Highest quality first. `fallback:curated-rules` is the bucket that gets cut.
CORPUS_PRIORITY = {
    "llm-written": 0,
    "llm:claude-written": 0,
    "friend:youtube-transcripts": 1,
    "fallback:curated-rules": 2,
}

MAX_TOTAL_HOURS = 200.0


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def rewrite_prefix(rec: dict, prefix: str) -> dict:
    """Prefix `audio` and `source.source_file` with a repo subdirectory."""
    rec["audio"] = prefix + rec["audio"]
    src = rec.get("source")
    if isinstance(src, dict) and src.get("source_file"):
        src["source_file"] = prefix + src["source_file"]
    return rec


def trim_cloned(cloned: list[dict], budget_hours: float) -> list[dict]:
    """Quality-priority trim: keep best sources whole, cut the fallback bucket."""
    ordered = sorted(
        cloned,
        key=lambda r: (
            CORPUS_PRIORITY.get((r.get("source") or {}).get("corpus", ""), 9),
            int(r["id"].split("-")[-1]),
        ),
    )
    kept: list[dict] = []
    acc = 0.0
    for rec in ordered:
        hours = rec["duration"] / 3600.0
        if acc + hours > budget_hours:
            continue
        kept.append(rec)
        acc += hours
    return kept


def fill_speakers(records: list[dict], speaker_map: dict) -> int:
    """Fill empty speaker_id values. Returns the number of records touched."""
    shrutilipi = speaker_map.get("shrutilipi", {})
    filled = 0
    for rec in records:
        if (rec.get("speaker_id") or "").strip():
            continue
        rid = rec["id"]
        uid = rid.rsplit("_", 1)[-1]
        if "shrutilipi_hindi" in rid and uid in shrutilipi:
            rec["speaker_id"] = shrutilipi[uid]
        elif "fleurs_hindi" in rid:
            rec["speaker_id"] = "fleurs_hindi:unknown"
        else:
            continue
        filled += 1
    return filled


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scraped", default="data/scraped_manifest.jsonl")
    ap.add_argument("--manual", default="data/manual_manifest.jsonl")
    ap.add_argument("--cloned", default="data/cloned_manifest.jsonl")
    ap.add_argument("--speaker-map", default="data/speaker_map.json")
    ap.add_argument("--out", default="dataset/manifest.jsonl")
    ap.add_argument("--max-hours", type=float, default=MAX_TOTAL_HOURS)
    args = ap.parse_args()

    scraped = read_jsonl(Path(args.scraped))
    manual = [rewrite_prefix(r, "manual/") for r in read_jsonl(Path(args.manual))]
    cloned_all = read_jsonl(Path(args.cloned))

    scraped_h = sum(r["duration"] for r in scraped) / 3600.0
    manual_h = sum(r["duration"] for r in manual) / 3600.0
    budget = args.max_hours - scraped_h - manual_h

    cloned = trim_cloned(cloned_all, budget)
    cloned = [rewrite_prefix(r, "cloned/") for r in cloned]
    cloned_h = sum(r["duration"] for r in cloned) / 3600.0

    combined = scraped + manual + cloned

    speaker_map_path = Path(args.speaker_map)
    speaker_map = (
        json.loads(speaker_map_path.read_text(encoding="utf-8"))
        if speaker_map_path.exists()
        else {}
    )
    filled = fill_speakers(combined, speaker_map)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for rec in combined:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    counts = collections.Counter(r["audio"].split("/")[0] for r in combined)
    total_h = sum(r["duration"] for r in combined) / 3600.0

    print(f"scraped : {len(scraped):6d} records  {scraped_h:8.3f} h")
    print(f"manual  : {len(manual):6d} records  {manual_h:8.3f} h")
    print(f"cloned  : {len(cloned):6d} records  {cloned_h:8.3f} h "
          f"(trimmed from {len(cloned_all)} / "
          f"{sum(r['duration'] for r in cloned_all)/3600.0:.3f} h)")
    print(f"total   : {len(combined):6d} records  {total_h:8.3f} h")
    print(f"groups  : {dict(counts)}")
    print(f"speakers filled: {filled}")
    print(f"written : {out}")
    return 0 if total_h <= args.max_hours else 1


if __name__ == "__main__":
    raise SystemExit(main())
