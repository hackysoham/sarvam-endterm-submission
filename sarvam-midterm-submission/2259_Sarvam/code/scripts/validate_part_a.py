"""Validate manifest.jsonl and audio clips against Part A specification."""
from __future__ import annotations

import json
import re
import sys

# Ensure UTF-8 output on Windows consoles to prevent cp1252 UnicodeEncodeError
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from pathlib import Path

import soundfile as sf

SENTENCE_FINAL = ("।", "?", "!", ".", "॥")
_DIGIT = re.compile(r"[0-9०-९]")
_LATIN = re.compile(r"[A-Za-z]")


def validate_manifest(dataset_dir: Path = Path("dataset")) -> int:
    manifest_path = dataset_dir / "manifest.jsonl"
    if not manifest_path.exists():
        print(f"Error: manifest file not found at {manifest_path}", file=sys.stderr)
        return 1

    lines = [line.strip() for line in manifest_path.read_text(encoding="utf-8").split("\n") if line.strip()]
    print(f"Validating {len(lines)} records in {manifest_path} against Part A (§3 & §5.2)...")

    issues: list[str] = []
    seen_ids: set[str] = set()
    total_sec = 0.0

    for i, line in enumerate(lines, 1):
        try:
            rec = json.loads(line)
        except Exception as e:
            issues.append(f"Line {i}: Invalid JSON: {e}")
            continue

        rid = rec.get("id", f"line_{i}")
        if rid in seen_ids:
            issues.append(f"{rid}: Duplicate record ID")
        seen_ids.add(rid)

        # 1. Required top-level fields
        for k in ("id", "audio", "duration", "source", "sentences", "hi_words", "translation_method"):
            if k not in rec:
                issues.append(f"{rid}: Missing required field '{k}'")

        # 2. Source fields
        src = rec.get("source", {})
        for k in ("corpus", "source_file", "start", "end", "synthetic"):
            if k not in src or src[k] in (None, ""):
                if not (k in ("start", "synthetic") and src.get(k) in (0, 0.0, False)):
                    issues.append(f"{rid}: Source field '{k}' is empty")

        if src.get("synthetic"):
            for k in ("model", "voice"):
                if not src.get(k):
                    issues.append(f"{rid}: Synthetic record requires source.{k}")

        # 3. Audio file checks
        audio_rel = rec.get("audio", "")
        ap = dataset_dir / audio_rel
        if not ap.exists():
            issues.append(f"{rid}: Audio file not found: {ap}")
        else:
            info = sf.info(str(ap))
            if info.channels != 1:
                issues.append(f"{rid}: Audio channels {info.channels} != 1 (must be mono)")
            if info.samplerate != 24000:
                issues.append(f"{rid}: Audio samplerate {info.samplerate} != 24000 Hz")
            if info.subtype != "PCM_16":
                issues.append(f"{rid}: Audio subtype {info.subtype} != PCM_16")

            dur = info.frames / info.samplerate
            rec_dur = rec.get("duration", 0.0)
            if abs(dur - rec_dur) > 0.05:
                issues.append(f"{rid}: Duration mismatch in manifest ({rec_dur:.3f}s) vs audio ({dur:.3f}s)")
            if dur > 60.0:
                issues.append(f"{rid}: Duration ({dur:.1f}s) exceeds 60s limit")
            total_sec += dur

        # 4. Sentences checks
        sentences = rec.get("sentences", [])
        if not sentences:
            issues.append(f"{rid}: No sentences in record")
        for s in sentences:
            t = s.get("hi_text", "").strip()
            if not t:
                issues.append(f"{rid}: Empty hi_text")
            if not t.endswith(SENTENCE_FINAL):
                issues.append(f"{rid}: hi_text does not end with sentence-final punctuation: {t[-10:]}")
            if _DIGIT.search(t):
                issues.append(f"{rid}: hi_text contains digits (must be spoken words in IndicVoices Level 1): '{t[:40]}...'")
            if _LATIN.search(t):
                issues.append(f"{rid}: hi_text contains Latin characters (English words must be in Devanagari): '{t[:40]}...'")
            if s.get("hi_start") is None or s.get("hi_end") is None:
                issues.append(f"{rid}: Sentence start/end timestamps missing")
            if not s.get("en_text", "").strip():
                issues.append(f"{rid}: Empty en_text")

            # Check for forbidden non-standard keys
            if "hi_punctuated" in s:
                issues.append(f"{rid}: Forbidden non-standard key 'hi_punctuated' found in sentence")
            if "hi_text_whisper" in s:
                issues.append(f"{rid}: Forbidden non-standard key 'hi_text_whisper' found in sentence")

        # 5. Word alignment checks
        hi_words = rec.get("hi_words", [])
        if not hi_words:
            issues.append(f"{rid}: Missing hi_words alignment")

        last_start, last_end = -1.0, 0.0
        for w in hi_words:
            w_str = w.get("w", "")
            if _DIGIT.search(w_str):
                issues.append(f"{rid}: Word '{w_str}' contains digits (must be spoken words)")
                break
            if _LATIN.search(w_str):
                issues.append(f"{rid}: Word '{w_str}' contains Latin characters (English words must be Devanagari)")
                break
            st = w.get("start", 0.0)
            en = w.get("end", 0.0)
            if st < 0 or en < st or st < last_start - 1e-6:
                issues.append(f"{rid}: Word times not ordered at '{w_str}' (start={st}, end={en})")
                break
            if st < last_end - 0.05:
                issues.append(f"{rid}: Word '{w_str}' overlaps previous word by >50ms")
                break
            last_start, last_end = st, en

    hours = total_sec / 3600.0
    print("\n--- VALIDATION SUMMARY ---")
    print(f"Total Records: {len(lines)}")
    print(f"Total Duration: {hours:.3f} hours ({total_sec:.2f} seconds)")

    if not issues:
        print("RESULT: PASS - 100% COMPLIANT WITH ALL PART A & SECTION 5.2 RULES!")
        return 0
    else:
        print(f"RESULT: FAIL - Found {len(issues)} issues:")
        for iss in issues[:15]:
            print(f"  [X] {iss}")
        return 1


if __name__ == "__main__":
    sys.exit(validate_manifest())
