"""Read-only sweep: start-silence cap (max_head_s) 5/6/8/10 s for each v9 version.
Reports pairs kept (real/synthetic, >=30 s), first-word mean/p90, LAAL mean, long pauses/min."""
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path.home() / "sarvam_v7/lora_finetuning/src"))
from build_plans_v9 import UNDER_TRANSLATED_RATIO, laal, load, pct  # noqa: E402
from sarvam_lora_sft.silence_v9 import POLICIES, build_plan, unshift_tokens  # noqa: E402

hi, links, split, pairs = load()
dur = {}
for name in ("train", "val"):
    import json
    for line in open(Path.home() / f"sarvam_v7_data/splits/{name}.jsonl", encoding="utf-8"):
        x = json.loads(line)
        dur[x["id"]] = x["duration"]
prep = []
for p in pairs:
    pid, pb = p["id"], p["part_b"]
    if pid not in hi or pid not in links:
        continue
    toks = pb["en_text"].split()
    if len(toks) != len(pb["words"]) or len(toks) != len(links[pid]):
        continue
    if len(toks) / max(1, len(hi[pid][0])) < UNDER_TRANSLATED_RATIO:
        continue
    s, e = unshift_tokens(pb["words"], pb["plan"])
    prep.append((pid, toks, s, e, float(pb["duration_trimmed"])))
n_all = len(prep)
real_all = sum(split.get(x[0]) == "real" for x in prep)
long_all = sum(dur.get(x[0], 0) >= 30 for x in prep)
print(f"candidates {n_all} (real {real_all}, synthetic {n_all-real_all}, >=30 s {long_all})")
print("base model: first word mean 4.63 s, p90 5.80 s (test set); LAAL mean 3.89 (test) / 4.47 (val suite)\n")
print(f"{'version':12s} {'cap':>4s} {'kept':>7s} {'kept%':>6s} {'real%kept':>9s} {'syn%kept':>9s} {'>=30s%kept':>10s}"
      f" {'fw mean':>8s} {'fw p90':>7s} {'LAAL':>6s} {'long/min':>8s}")
for base in ("exact", "tight", "safe"):
    for hold in (0.0, 3.0):
        for cap in (5.0, 6.0, 8.0, 10.0):
            pol = dataclasses.replace(POLICIES[base], sent_hold_s=hold, max_head_s=cap)
            fw, la, nl, span, kept = [], [], 0, 0.0, []
            for pid, toks, s, e, en_s in prep:
                ends, clip = hi[pid]
                r = build_plan(toks, s, e, links[pid], ends, clip, en_s, pol)
                if r["status"] != "ok":
                    continue
                kept.append(pid)
                w = r["words"]
                st = [x["start"] for x in w]
                fw.append(st[0])
                la.append(laal(st, clip, len(w)))
                nl += sum(b["start"] - a["end"] > 1.0 for a, b in zip(w, w[1:]))
                span += (w[-1]["end"] - st[0]) / 60
            kr = sum(split.get(k) == "real" for k in kept)
            kl = sum(dur.get(k, 0) >= 30 for k in kept)
            name = base + ("+hold3" if hold else "")
            print(f"{name:12s} {cap:4.0f} {len(kept):7d} {len(kept)/n_all:6.1%} {kr/real_all:9.1%} "
                  f"{(len(kept)-kr)/(n_all-real_all):9.1%} {kl/long_all:10.1%} {sum(fw)/len(fw):8.2f} "
                  f"{pct(fw,.9):7.2f} {sum(la)/len(la):6.2f} {nl/span:8.2f}", flush=True)
