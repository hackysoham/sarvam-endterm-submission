"""Copy only the new-clip JSONs whose uid is in the 110-hour selection into outputs_110/.

Stages 1-2 write pipeline-format JSONs (id/audio/duration/source/sentences); the uid for each
clip lives in data/scraped/dataset_manifest.json, so the filter joins on the clip stem.
"""
import csv
import json
import shutil
from pathlib import Path

BASE = Path("/workspace/Bill-Cipher")
SEL = Path("/workspace/selected_110_hours_manifest.csv")
OUT = BASE / "outputs_110"

sel = set()
with SEL.open() as f:
    for r in csv.DictReader(f):
        if r["uid"]:
            sel.add(r["uid"])
print(f"selected uids: {len(sel)}")

manifest = json.load((BASE / "data/scraped/dataset_manifest.json").open())
clip2uid = {Path(e["clip"]).stem: e["uid"] for e in manifest if e.get("uid")}
print(f"new clips in manifest: {len(clip2uid)}")

if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)

kept = 0
missing = 0
for f in (BASE / "outputs").glob("*.json"):
    uid = clip2uid.get(f.stem)
    if not uid:
        continue  # old record, not part of this run
    if uid in sel:
        shutil.copy2(f, OUT / f.name)
        kept += 1
    else:
        missing += 1

print(f"copied {kept} new clips into {OUT} | dropped {missing} unselected new clips")
