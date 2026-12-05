"""Report how much of the old 23,129-record set falls inside the 110-hour selection."""
import collections
import csv
import json

SEL = "/workspace/selected_110_hours_manifest.csv"
OLD = "/workspace/old_dataset/manifest.jsonl"

sel = {}
with open(SEL) as f:
    for r in csv.DictReader(f):
        if r["uid"]:
            sel[r["uid"]] = float(r["duration_sec"] or 0)

print("selected uids: %d | %.2f h" % (len(sel), sum(sel.values()) / 3600))

old = []
with open(OLD) as f:
    for line in f:
        d = json.loads(line)
        uid = d["id"].split("_")[-1]
        old.append((uid, d))

match = [(u, d) for u, d in old if u in sel]
print("old rows: %d | matched: %d | %.2f h" % (len(old), len(match), sum(d["duration"] for _, d in match) / 3600))
print("old rows not selected: %d" % (len(old) - len(match)))

by = collections.Counter(d["source"]["corpus"] for _, d in match)
hours = collections.defaultdict(float)
for _, d in match:
    hours[d["source"]["corpus"]] += d["duration"]
for k, v in sorted(by.items(), key=lambda x: -hours[x[0]]):
    print(f"  {v:6d} clips  {hours[k]/3600:7.2f} h  {k}")

sel_old = sum(sel[u] for u, _ in match)
print("selection hours covered by old set: %.2f h" % (sel_old / 3600))
print("selection hours still needed from new run: %.2f h" % ((sum(sel.values()) - sel_old) / 3600))
