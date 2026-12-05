"""Read-only: run text->MFA mapping on the v9 dataset's val/test (and train if present) manifests."""
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path.home() / "sarvam_v7/lora_finetuning/src"))
from sarvam_lora_sft import text_mfa_map as tm  # noqa: E402

M = Path(os.path.expandvars("/mnt/localssd/$USER/datasets/v9_final_meta"))
print("num2words:", tm._num2words is not None)
for split in ("val", "test", "train"):
    f = M / f"splits/{split}/manifest.jsonl"
    if not f.exists():
        continue
    t0 = time.time()
    status, kinds, ex_drop, ex_fuzzy = Counter(), Counter(), [], []
    n = 0
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        e = r["english"]
        res = tm.map_text_to_mfa(e["text"], e["words"])
        n += 1
        status[res["status"]] += 1
        st = res.get("stats") or {}
        if res["status"] == "ok":
            kinds["one_to_one" if st["one_to_one"] else "remapped"] += 1
            kinds["fuzzy_words"] += st["fuzzy"]
            if st["fuzzy"] and len(ex_fuzzy) < 6:
                bad = [w["word"] for w in res["words"]]
                ex_fuzzy.append((e["text"][:140], " ".join(x["word"] for x in e["words"])[:140]))
        elif len(ex_drop) < 6:
            ex_drop.append((res["status"], e["text"][:140], " ".join(x["word"] for x in e["words"])[:140]))
    print(f"\n{split}: {n} rows in {time.time()-t0:.1f}s  status {dict(status)}  {dict(kinds)}")
    for s, a, b in ex_drop:
        print(" DROP", s, "\n   TEXT:", a, "\n   MFA :", b)
    for a, b in ex_fuzzy:
        print(" FUZZY\n   TEXT:", a, "\n   MFA :", b)
