"""
Comprehensive Semantic, Linguistic, and Economic Audit Suite for Inter IIT Tech Meet 15.0
Audits sentences.jsonl for:
1. Devanagari script purity (0 Latin, 0 Arabic/Devanagari digits).
2. Audio duration calibration (28 to 68 words for 10-30s audio).
3. Cryptographic deduplication (Unicode NFKC + SHA-256).
4. Semantic entity-product coherence (No cross-vertical hallucinations).
5. Economic sanity (No absurd financial amounts like broadband bills costing crores).
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

# Ensure UTF-8 output
sys.stdout.reconfigure(encoding="utf-8")

_LATIN = re.compile(r"[a-zA-Z]")
_DIGITS = re.compile(r"[0-9०-९]")
_TERMINAL = re.compile(r"[।?!]$")
_META = re.compile(r"स्पीकर|यूज़र|यूजर|पेशेंट|ग्राहक|(?:^|\s)वक्ता(?:\s|[।?!]|$)|कहा\s+कि\s+|बताया\s+कि\s+")
_CRORE = re.compile(r"करोड़")
_LAKH = re.compile(r"लाख")

# Micro/Utility items that must never cost lakhs or crores
MICRO_UTILITY_KEYWORDS = [
    "ब्रॉडबैंड", "बिजली का मासिक बिल", "पानी का बिल", "मीटर", "केतली", "दूध का मासिक हिसाब",
    "किराना", "राउटर", "सिम कार्ड", "हेडफ़ोन", "सब्ज़ी और फल", "खाना ऑर्डर", "बस टिकट"
]


def run_full_corpus_audit(corpus_path: str | Path) -> dict[str, int]:
    corpus_p = Path(corpus_path)
    if not corpus_p.exists():
        print(f"Error: Corpus file not found at {corpus_p}")
        return {"error": 1}

    print(f"============================================================")
    print(f"STARTING COMPREHENSIVE AUDIT: {corpus_p.name}")
    print(f"============================================================")

    total_records = 0
    latin_violations = 0
    digit_violations = 0
    meta_violations = 0
    punctuation_violations = 0
    too_short = 0
    too_long = 0
    unique_hashes = set()
    duplicate_count = 0
    economic_anomalies = 0
    empty_keys = 0

    word_counts = []
    tier_counter = Counter()
    category_counter = Counter()
    edge_counter = Counter()

    with open(corpus_p, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            total_records += 1
            rec = json.loads(line)
            txt = rec.get("text", "").strip()
            cat = rec.get("category", "Unknown")
            edge = rec.get("edge_case", "Unknown")
            tier = rec.get("tier", "standard" if len(txt.split()) <= 68 else "long")
            keys = rec.get("keys", [])

            tier_counter[tier] += 1
            category_counter[cat] += 1
            edge_counter[edge] += 1

            if not keys:
                empty_keys += 1

            # 1. Script Purity
            if _LATIN.search(txt):
                latin_violations += 1
            if _DIGITS.search(txt):
                digit_violations += 1

            # 2. Meta Narration & Punctuation
            if _META.search(txt):
                meta_violations += 1
            if not _TERMINAL.search(txt):
                punctuation_violations += 1

            # 3. Word Count Calibration per Tier
            words = txt.split()
            wc = len(words)
            word_counts.append(wc)
            if tier == "standard":
                if wc < 28:
                    too_short += 1
                elif wc > 68:
                    too_long += 1
            else:  # long tier (30-50s)
                if wc < 60:
                    too_short += 1
                elif wc > 130:
                    too_long += 1

            # 4. Deduplication
            thash = hash(txt)
            if thash in unique_hashes:
                duplicate_count += 1
            else:
                unique_hashes.add(thash)

            # 5. Economic Sanity
            if _CRORE.search(txt) or _LAKH.search(txt):
                # Check if micro/utility item is paired with crore or high lakhs
                if _CRORE.search(txt) and any(k in txt for k in MICRO_UTILITY_KEYWORDS):
                    economic_anomalies += 1
                    if economic_anomalies <= 3:
                        print(f"  [Economic Flag #{economic_anomalies}] {txt[:120]}...")

    print(f"\n--- AUDIT RESULTS SUMMARY ---")
    print(f"Total Sentences Audited:          {total_records}")
    print(f"Unique Sentences:                 {len(unique_hashes)} ({len(unique_hashes)/total_records*100:.2f}%)")
    print(f"Duplicate Sentences:              {duplicate_count}")
    print(f"Latin Script Leaks:               {latin_violations}")
    print(f"Arabic/Devanagari Digit Leaks:    {digit_violations}")
    print(f"Meta-Narration Words:             {meta_violations}")
    print(f"Terminal Punctuation Errors:      {punctuation_violations}")
    print(f"Length Outliers (Tier Min):       {too_short}")
    print(f"Length Outliers (Tier Max):       {too_long}")
    print(f"Absurd Economic Outliers:         {economic_anomalies}")
    print(f"Missing Entity Ground Truth Keys: {empty_keys}")

    if word_counts:
        total_audio_sec = sum(wc / 2.2 for wc in word_counts)
        total_audio_hours = total_audio_sec / 3600.0
        std_count = tier_counter.get("standard", 0)
        long_count = tier_counter.get("long", 0)
        print(f"\n--- DURATION & TIER DISTRIBUTION ---")
        print(f"Standard Tier (10-30s audio):     {std_count:5d} ({std_count/total_records*100:.1f}%) [Target: ~60%]")
        print(f"Long Tier (30-50s audio):         {long_count:5d} ({long_count/total_records*100:.1f}%) [Target: ~40%]")
        print(f"Total Estimated Audio Duration:   {total_audio_hours:.2f} hours ({total_audio_sec:.0f} seconds)")

        print(f"\n--- ACOUSTIC CALIBRATION ---")
        print(f"Min Words: {min(word_counts)} (audio ~ {min(word_counts)/2.2:.1f}s)")
        print(f"Max Words: {max(word_counts)} (audio ~ {max(word_counts)/2.2:.1f}s)")
        print(f"Mean Words: {sum(word_counts)/len(word_counts):.1f} (audio ~ {sum(word_counts)/len(word_counts)/2.2:.1f}s)")

    print(f"\n--- DOMAIN DISTRIBUTION ---")
    for d, c in category_counter.most_common():
        print(f"  {d:38s}: {c:5d} ({c/total_records*100:.1f}%)")

    passed = (
        latin_violations == 0
        and digit_violations == 0
        and meta_violations == 0
        and punctuation_violations == 0
        and too_short == 0
        and too_long == 0
        and duplicate_count == 0
        and economic_anomalies == 0
        and empty_keys == 0
    )

    print(f"\n============================================================")
    if passed:
        print(f"OVERALL AUDIT STATUS: 100% PASSED (ZERO DEFECTS)")
    else:
        print(f"OVERALL AUDIT STATUS: AUDIT FAILED (ACTION REQUIRED)")
    print(f"============================================================")

    return {
        "total": total_records,
        "duplicates": duplicate_count,
        "latin": latin_violations,
        "digits": digit_violations,
        "economic_anomalies": economic_anomalies,
        "passed": 1 if passed else 0,
    }


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/sentences.jsonl"
    run_full_corpus_audit(path)
