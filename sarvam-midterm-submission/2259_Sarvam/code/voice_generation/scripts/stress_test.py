import sys, os
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.text_generation.specs.archetypes import generate_edge_case_spec
from src.text_generation.audit.guard import audit_text
from collections import Counter

fails = 0
edge_types = Counter()
word_counts = []

for i in range(500):
    spec = generate_edge_case_spec()
    fb = spec['fallback']
    ok, reason = audit_text(fb)
    edge_types[spec['edge_type']] += 1
    word_counts.append(len(fb.split()))
    if not ok:
        fails += 1
        etype = spec['edge_type']
        print(f"FAIL #{fails} [{etype}]: {reason}")
        print(f"  Text: {fb[:150]}...")

print(f"\n=== STRESS TEST RESULTS (500 samples) ===")
print(f"Pass rate: {500-fails}/500 ({(500-fails)/5:.1f}%)")
print(f"Failures:  {fails}")
print(f"Word count range: {min(word_counts)} - {max(word_counts)} (target: 28-68)")
print(f"Avg words: {sum(word_counts)/len(word_counts):.1f}")
print(f"\nEdge type distribution:")
for et, cnt in sorted(edge_types.items(), key=lambda x:-x[1]):
    print(f"  {et}: {cnt} ({cnt/5:.1f}%)")
