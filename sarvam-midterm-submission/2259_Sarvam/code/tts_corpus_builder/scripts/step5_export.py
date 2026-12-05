"""
scripts/step5_export.py
───────────────────────
Step 5: Exports the final, clean corpus in formats compatible with:
  1. output/sentences.jsonl     — Direct input text_source for Mr-Meeseks (Inter IIT Sarvam TTS)
                                  Includes id, text, category, corpus, keys (named entities),
                                  channel, title, url, video_id, word_count, est_duration_sec
  2. output/manifest.jsonl      — Full ManifestRecord schema from Mr-Meeseks (src/schema.py)
                                  Includes source (with channel, title, url), sentences, pipeline
  3. output/final_corpus.jsonl  — Standard JSONL with all metadata for general TTS pipelines
  4. output/metadata.csv        — LJSpeech pipe-delimited format (id|text|text)
"""

import json
import csv
import sys
from pathlib import Path
from collections import defaultdict

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from utils.config_loader import load_config
from utils.normalizer import normalize_to_ps_devanagari

ROOT = Path(__file__).parent.parent
OUTPUT_DIR = ROOT / "output"
GAZETTEERS_DIR = ROOT / "gazetteers"
PACKED_PATH = OUTPUT_DIR / "packed_clips.jsonl"


def load_all_gazetteer_entities() -> list[str]:
    """Load all entities across gazetteer files to populate 'keys' for Mr-Meeseks."""
    entities = []
    if GAZETTEERS_DIR.exists():
        for f in GAZETTEERS_DIR.glob("*.txt"):
            for line in f.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    entities.append(line)
    # Sort by length descending so longer phrases match first
    entities.sort(key=len, reverse=True)
    return entities


def find_keys_in_text(text: str, entities: list[str]) -> list[str]:
    """Find named entities present in text to populate the keys field."""
    found = []
    for e in entities:
        if e in text:
            found.append(e)
            if len(found) >= 10:  # limit to top 10 keys per clip
                break
    return found


def run(domain: str | None = None):
    cfg = load_config()
    export_jsonl: bool = cfg.get("export_jsonl", True)
    export_csv: bool = cfg.get("export_csv", True)
    wps: float = cfg.get("words_per_sec", 2.2)

    if not PACKED_PATH.exists():
        print("  [X] packed_clips.jsonl not found. Run step 3 first.")
        return

    records: list[dict] = []
    with open(PACKED_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if domain is None or r.get("domain") == domain:
                    records.append(r)

    if not records:
        print(f"  [X] No records found{' for domain: ' + domain if domain else ''}.")
        return

    # ── 1. Normalize to 100% Devanagari PS Compliance (0 digits, 0 Latin) ───
    for r in records:
        norm_text = normalize_to_ps_devanagari(r["text"])
        r["text"] = norm_text
        r["word_count"] = len(norm_text.split())
        r["est_duration_sec"] = round(len(norm_text.split()) / wps, 1)

    # ── 2. Strict Duration Enforcement (10s to 60s guarantee) ───────────────
    lo_w: int = cfg.get("clip_min_words", 22)   # 22 words / 2.2 wps = 10.0 sec
    hi_w: int = cfg.get("clip_max_words", 120)  # 120 words / 2.2 wps = 54.5 sec (safety cap under 60s)

    filtered_records = []
    dropped_short = 0
    dropped_long = 0
    for r in records:
        wc = r["word_count"]
        if wc < lo_w:
            dropped_short += 1
        elif wc > hi_w:
            dropped_long += 1
        else:
            filtered_records.append(r)

    if dropped_short or dropped_long:
        print(f"  [i] Strict Duration Guard: pruned {dropped_short} clips < 10s and {dropped_long} clips > 60s.")

    records = filtered_records
    if not records:
        print("  [X] No valid records remain after strict 10–60s filtering.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    gazetteer_entities = load_all_gazetteer_entities()

    # ── 1. Export sentences.jsonl (Direct input for Mr-Meeseks text_source) ──
    sentences_path = OUTPUT_DIR / "sentences.jsonl"
    with open(sentences_path, "w", encoding="utf-8") as f:
        for r in records:
            text = r["text"]
            keys = find_keys_in_text(text, gazetteer_entities)
            item = {
                "id": r["id"],
                "text": text,
                "category": r.get("domain", "general"),
                "corpus": r.get("domain", "youtube-transcripts"),
                "keys": keys,
                "channel": r.get("channel", ""),
                "title": r.get("title", ""),
                "url": r.get("url", f"https://www.youtube.com/watch?v={r.get('video_id', '')}"),
                "video_id": r.get("video_id", ""),
                "word_count": r.get("word_count", len(text.split())),
                "est_duration_sec": r.get("est_duration_sec", round(len(text.split()) / wps, 1)),
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"\n  [OK] Mr-Meeseks sentences.jsonl saved -> {sentences_path}")

    # ── 2. Export manifest.jsonl (Conforming to Mr-Meeseks src/schema.py) ───
    manifest_path = OUTPUT_DIR / "manifest.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for r in records:
            duration = float(r.get("est_duration_sec", round(r.get("word_count", 0) / wps, 3)))
            dom = r.get("domain", "general")
            vid_id = r.get("video_id", "")
            channel = r.get("channel", "")
            title = r.get("title", "")
            url = r.get("url", f"https://www.youtube.com/watch?v={vid_id}")

            manifest_rec = {
                "id": r["id"],
                "audio": f"audio/{r['id']}.wav",
                "duration": round(duration, 3),
                "speaker_id": f"{dom}_speaker",
                "source": {
                    "corpus": dom,
                    "source_file": f"{vid_id}.txt",
                    "start": 0.0,
                    "end": round(duration, 3),
                    "synthetic": True,
                    "model": "omnivoice",
                    "voice": "default",
                    "channel": channel,
                    "video_title": title,
                    "url": url,
                },
                "sentences": [
                    {
                        "hi_text": r["text"],
                        "hi_start": None,
                        "hi_end": None,
                        "en_text": "",
                        "en_alt": [],
                    }
                ],
                "hi_words": [],
                "translation_method": "",
                "pipeline": {
                    "channel": channel,
                    "video_title": title,
                    "url": url,
                    "domain": dom,
                    "word_count": r.get("word_count", len(r["text"].split())),
                },
            }
            f.write(json.dumps(manifest_rec, ensure_ascii=False) + "\n")
    print(f"  [OK] Mr-Meeseks manifest.jsonl saved  -> {manifest_path}")

    # ── 3. Export final_corpus.jsonl (General TTS format) ───────────────────
    if export_jsonl:
        jsonl_path = OUTPUT_DIR / "final_corpus.jsonl"
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for r in records:
                row_copy = dict(r)
                if "url" not in row_copy:
                    row_copy["url"] = f"https://www.youtube.com/watch?v={r.get('video_id', '')}"
                f.write(json.dumps(row_copy, ensure_ascii=False) + "\n")
        print(f"  [OK] final_corpus.jsonl saved         -> {jsonl_path}")

    # ── 4. Export LJSpeech CSV (with UTF-8 BOM for Excel compatibility) ────
    if export_csv:
        csv_path = OUTPUT_DIR / "metadata.csv"
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            # LJSpeech format: id|original_text|normalized_text (no header)
            writer = csv.writer(f, delimiter="|", quoting=csv.QUOTE_NONE, escapechar="\\")
            for r in records:
                writer.writerow([r["id"], r["text"], r["text"]])
        print(f"  [OK] LJSpeech metadata.csv saved      -> {csv_path}")

        # ── 5. Export Excel-friendly Spreadsheet CSV ────────────────────────
        sheet_path = OUTPUT_DIR / "corpus_spreadsheet.csv"
        with open(sheet_path, "w", encoding="utf-8-sig", newline="") as f:
            fieldnames = ["id", "domain", "est_duration_sec", "word_count", "text", "channel", "title", "url"]
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for r in records:
                writer.writerow(r)
        print(f"  [OK] Excel spreadsheet CSV saved      -> {sheet_path}")

    # ── Summary Statistics ──────────────────────────────────────────────────
    total_words = sum(r["word_count"] for r in records)
    total_secs = sum(r["est_duration_sec"] for r in records)
    total_hrs = total_secs / 3600

    bin_counts = defaultdict(int)
    for r in records:
        sec = r["est_duration_sec"]
        if sec < 20:
            bin_counts["10–20s"] += 1
        elif sec < 40:
            bin_counts["20–40s"] += 1
        else:
            bin_counts["40–60s"] += 1

    domain_hrs: dict[str, float] = defaultdict(float)
    domain_clips: dict[str, int] = defaultdict(int)
    for r in records:
        domain_hrs[r["domain"]] += r["est_duration_sec"] / 3600
        domain_clips[r["domain"]] += 1

    print("\n" + "=" * 65)
    print("  [STATS] FINAL CORPUS SUMMARY (Mr-Meeseks Compatible)")
    print("=" * 65)
    print(f"  Total clips      : {len(records):,}")
    print(f"  Total words      : {total_words:,}")
    print(f"  Est. total hours : {total_hrs:.1f} hrs (at {wps} w/s)")
    print(f"  Avg clip length  : {total_secs / len(records):.1f} s")
    print()
    print("  Duration Distribution:")
    for label, count in sorted(bin_counts.items()):
        pct = count / len(records) * 100
        print(f"    {label:<10}  {count:>5} clips  ({pct:.1f}%)")
    print()
    print("  Domain Breakdown:")
    print(f"  {'Domain':<22} {'Clips':>6}  {'Est. Hrs':>8}")
    print(f"  {'-'*22}  {'-'*6}  {'-'*8}")
    for dom in sorted(domain_hrs.keys()):
        print(f"  {dom:<22} {domain_clips[dom]:>6}  {domain_hrs[dom]:>7.2f}h")
    print("=" * 65)

    # Quality check against Mr-Meeseks rules
    lo_w: int = cfg.get("clip_min_words", 22)
    hi_w: int = cfg.get("clip_max_words", 120)
    out_of_range = [r for r in records if not (lo_w <= r["word_count"] <= hi_w)]
    no_punct = [r for r in records if not r["text"].rstrip()[-1:] in {"।", ".", "?", "!"}]

    print("\n  Quality Checks (Mr-Meeseks PS Rules):")
    if out_of_range:
        print(f"  [!] {len(out_of_range)} clips outside word range [{lo_w}, {hi_w}]")
    else:
        print(f"  [OK] All clips within word range [{lo_w}, {hi_w}] (10-60s)")
    if no_punct:
        print(f"  [!] {len(no_punct)} clips missing sentence-final punctuation")
    else:
        print(f"  [OK] All clips end with sentence-final punctuation")
    print()


if __name__ == "__main__":
    run()
