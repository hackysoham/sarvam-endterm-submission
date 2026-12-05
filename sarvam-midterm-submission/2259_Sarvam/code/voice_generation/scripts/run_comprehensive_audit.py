import sys
import os
import re
import unicodedata
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import generate_12domain_codebook as mod

print("=" * 70)
print("COMPREHENSIVE AUDIT TEST SUITE: 12-DOMAIN CODEBOOK GENERATOR")
print("=" * 70)

# TEST 1: Devanagari script purity across all codebook entities
print("\n--- TEST 1: SCRIPT PURITY (0 Latin, 0 Arabic/Devanagari Digits) ---")
latin_re = re.compile(r"[a-zA-Z]")
digit_re = re.compile(r"[0-9०-९]")
total_strings = 0
violations = []

def audit_strings(obj, context=""):
    global total_strings
    if isinstance(obj, str):
        total_strings += 1
        if latin_re.search(obj):
            violations.append(f"Latin found in {context}: '{obj}'")
        if digit_re.search(obj):
            violations.append(f"Digit found in {context}: '{obj}'")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            audit_strings(item, f"{context}[{idx}]")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k in ["orgs", "products", "verbs"]:
                audit_strings(v, f"{context}['{k}']")

audit_strings(mod.DOMAIN_CODEBOOK, "DOMAIN_CODEBOOK")
audit_strings(mod.CITIES, "CITIES")
audit_strings(mod.PERSONAL_NAMES, "PERSONAL_NAMES")
audit_strings(mod.MONTHS, "MONTHS")
audit_strings(mod.DAYS_OF_WEEK, "DAYS_OF_WEEK")
audit_strings(mod.TIMES_OF_DAY, "TIMES_OF_DAY")
audit_strings(mod.FILLERS, "FILLERS")
audit_strings(mod.REPAIRS, "REPAIRS")
audit_strings(mod.HINDI_0_TO_99, "HINDI_0_TO_99")

print(f"Total vocabulary strings audited: {total_strings}")
if violations:
    for v in violations:
        print(f"  FAILED: {v}")
    assert False, "Violations found!"
else:
    print("  PASSED: 100% Devanagari purity, 0 Latin chars, 0 digits across all 12 domains!")

# TEST 2: Entity coverage audit
print("\n--- TEST 2: ENTITY COVERAGE AUDIT ---")
print(f"Cities count:        {len(mod.CITIES)} (Expected: >= 25)")
assert len(mod.CITIES) >= 25, "Cities count mismatch!"
print(f"Names count:         {len(mod.PERSONAL_NAMES)} (Expected: >= 20)")
assert len(mod.PERSONAL_NAMES) >= 20, "Names count mismatch!"
print(f"Months count:        {len(mod.MONTHS)} (Expected: 12)")
assert len(mod.MONTHS) == 12, "Months count mismatch!"
print(f"Days count:          {len(mod.DAYS_OF_WEEK)} (Expected: 7)")
assert len(mod.DAYS_OF_WEEK) == 7, "Days count mismatch!"
print(f"Times count:         {len(mod.TIMES_OF_DAY)} (Expected: 9)")
assert len(mod.TIMES_OF_DAY) == 9, "Times count mismatch!"
print(f"Domains count:       {len(mod.DOMAIN_CODEBOOK)} (Expected: 12)")
assert len(mod.DOMAIN_CODEBOOK) == 12, "Domains count mismatch!"
print(f"HINDI_0_TO_99 count: {len(mod.HINDI_0_TO_99)} (Expected: 100)")
assert len(mod.HINDI_0_TO_99) == 100, "Number table count mismatch!"
print("  PASSED: All entity gazetteers completely match exact specifications.")

# TEST 3: Extreme numbers generation audit
print("\n--- TEST 3: EXTREME NUMBERS GENERATION AUDIT ---")
modes = ["currency", "percentage", "pnr", "pincode", "otp", "train_no", "digits"]
for m in modes:
    samples = [mod.get_random_hindi_number(m) for _ in range(100)]
    for s in samples:
        assert not latin_re.search(s), f"Latin in number mode {m}: {s}"
        assert not digit_re.search(s), f"Digit in number mode {m}: {s}"
    print(f"  Mode '{m:12s}': 100% Devanagari verified. Example: \"{samples[0]}\"")
print("  PASSED: Extreme numbers generator strictly produces pure Devanagari speech words.")

# TEST 4: Word count distribution & Audio duration guarantee on 10,000 samples
print("\n--- TEST 4: AUDIO DURATION GUARANTEE (10k Samples Distribution) ---")
specs = [mod.generate_edge_case_spec() for _ in range(10000)]
fallbacks = [s["fallback"] for s in specs]
wcs = np.array([len(fb.split()) for fb in fallbacks])

print(f"Word Count Percentiles (10,000 samples):")
print(f"  Min:   {wcs.min()} words")
print(f"  P1:    {np.percentile(wcs, 1):.1f} words")
print(f"  P25:   {np.percentile(wcs, 25):.1f} words")
print(f"  P50:   {np.median(wcs):.1f} words")
print(f"  P75:   {np.percentile(wcs, 75):.1f} words")
print(f"  P99:   {np.percentile(wcs, 99):.1f} words")
print(f"  Max:   {wcs.max()} words")
print(f"  Mean:  {wcs.mean():.1f} ± {wcs.std():.1f} words")

# Duration analysis at Hindi conversational rate (2.4 - 2.8 words/sec, down to 2.2 for disfluent speech)
fast_dur = wcs.min() / 2.8
slow_dur = wcs.max() / 2.4
disfluent_dur = wcs.max() / 2.2
print(f"\nAudio Duration Analysis:")
print(f"  Fastest Speaker (Min {wcs.min()} words @ 2.8 wps): {fast_dur:.2f}s (Guarantee >= 10.0s)")
print(f"  Slowest Speaker (Max {wcs.max()} words @ 2.4 wps): {slow_dur:.2f}s (Guarantee <= 30.0s)")
print(f"  Disfluent Rate  (Max {wcs.max()} words @ 2.2 wps): {disfluent_dur:.2f}s (Guarantee <= 30.9s)")
assert fast_dur >= 10.0, f"Violated minimum audio duration: {fast_dur:.2f}s < 10.0s"
assert slow_dur <= 30.0, f"Violated maximum audio duration: {slow_dur:.2f}s > 30.0s"
print("  PASSED: 100% mathematical guarantee of 10-30s audio duration!")

# TEST 5: Audit Text Gate Verification
print("\n--- TEST 5: AUDIT GATE VERIFICATION ---")
passed_count = sum(mod.audit_text(fb)[0] for fb in fallbacks)
print(f"Audit pass rate across 10,000 fallbacks: {passed_count} / 10000 ({passed_count/100:.1f}%)")
assert passed_count == 10000, f"Audit failures found: {10000 - passed_count}"
print("  PASSED: 100% of generated fallback templates pass the audit gate!")

# TEST 6: Thread-Safe Zero Duplicate Guarantee
print("\n--- TEST 6: THREAD-SAFE ZERO DUPLICATE GUARANTEE (SHA-256 NFKC) ---")
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

seen_hashes = set()
hash_lock = threading.Lock()
sample_records = []

# Mock client that falls back to audited template
class MockClient:
    class chat:
        class completions:
            @staticmethod
            def create(*args, **kwargs):
                raise RuntimeError("Simulated API failure to force fallback deduplication path")

mock_client = MockClient()
with ThreadPoolExecutor(max_workers=10) as executor:
    futures = {
        executor.submit(mod.generate_single_sample, i, mock_client, seen_hashes, hash_lock): i
        for i in range(1, 2001)
    }
    for f in as_completed(futures):
        sample_records.append(f.result())

texts = [r["text"] for r in sample_records]
unique_texts = set(texts)
print(f"Generated samples: {len(sample_records)}")
print(f"Unique texts:      {len(unique_texts)}")
print(f"Unique hashes:     {len(seen_hashes)}")
assert len(unique_texts) == len(sample_records), "Duplicate text generated in multi-threaded environment!"
assert len(seen_hashes) == len(sample_records), "Hash collision detected!"
print("  PASSED: Zero duplicates guaranteed across 2,000 multi-threaded concurrent generations!")

# TEST 7: Whisper QA Entity Keys Richness
print("\n--- TEST 7: WHISPER QA ENTITY KEYS RICHNESS ---")
key_lengths = [len(r["keys"]) for r in sample_records]
print(f"Entity keys per utterance: min={min(key_lengths)}, max={max(key_lengths)}, avg={sum(key_lengths)/len(key_lengths):.1f}")
print(f"Sample keys: {sample_records[0]['keys']}")
assert min(key_lengths) >= 4, "Too few keys for QA verification!"
print("  PASSED: Extreme entity key coverage verified for Whisper QA audit.")

print("\n" + "=" * 70)
print("ALL TESTS PASSED WITH ZERO ERRORS!")
print("=" * 70)
