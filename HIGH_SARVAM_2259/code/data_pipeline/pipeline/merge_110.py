"""Merge the filtered old archive and the newly exported clips into the 110-hour selection.

Both sides use the same layout (manifest.jsonl + source_audio/...), and the uid is the last
token of each record id, so the merge is a uid filter plus an audio copy.
"""
import csv
import json
import shutil
from pathlib import Path

SEL = Path("/workspace/selected_110_hours_manifest.csv")
OLD_ROOT = Path("/workspace/old_dataset")
NEW_ROOT = Path("/workspace/Bill-Cipher/dataset_new")
OUT = Path("/workspace/final_110h")

sel = set()
with SEL.open() as f:
    for r in csv.DictReader(f):
        if r["uid"]:
            sel.add(r["uid"])
print(f"selection: {len(sel)} uids")


def uid_of(rid: str) -> str:
    return rid.split("_")[-1]


OUT.mkdir(parents=True, exist_ok=True)
rows = []
copied = 0
missing = 0

for root in (OLD_ROOT, NEW_ROOT):
    man = root / "manifest.jsonl"
    if not man.exists():
        print(f"skip {man} (missing)")
        continue
    kept = 0
    for line in man.open(encoding="utf-8"):
        if not line.strip():
            continue
        d = json.loads(line)
        if uid_of(d["id"]) not in sel:
            continue
        src = root / d["audio"]
        if not src.exists():
            missing += 1
            continue
        dst = OUT / d["audio"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(src, dst)
            copied += 1
        rows.append(d)
        kept += 1
    print(f"{root.name}: kept {kept}")

with (OUT / "manifest.jsonl").open("w", encoding="utf-8") as f:
    for d in rows:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")

hours = sum(float(r.get("duration") or 0) for r in rows) / 3600
print(f"FINAL: {len(rows)} records | {hours:.2f} h | audio copied {copied} | missing {missing}")
