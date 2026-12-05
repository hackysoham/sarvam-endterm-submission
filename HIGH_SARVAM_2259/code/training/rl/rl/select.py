"""Selection (SPEC 9, 11; safety item 4). Val only.

    python -m rl.select sweep  --runs lr3e-6,lr1e-5 --ref v9_best_mini      -> configs/sweep_pick.json
    python -m rl.select final  --ref v9_best [--stage checkpoints|variants]  -> configs/selection.json

Feasible (vs the reference v9_best on the same suite): chrF++ >= ref - 0.5, flips <= ref, entity recall >=
ref - 0.01, UTMOS >= ref - 0.05, noise-only clips with words <= ref (the last two only when measured), and
no dev abort. Among feasible: lowest mean L3-style lag, tie (within 0.01 s) -> lowest end offset.
Audio timing (safety item 4): every candidate also reports audio-based start / end offsets next to the text
ones; a candidate whose audio end-offset gain is < 0.5 x its text gain is flagged, and agreeing candidates
are preferred (timing.preference_key) before the lag order.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .common import ROOT, log, write_json
from .timing import agreement, preference_key


def dev_rows() -> list[dict]:
    p = ROOT / "logs" / "rl_dev.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.is_file() else []


def latest(name: str) -> dict | None:
    rs = [r for r in dev_rows() if r.get("name") == name]
    return rs[-1] if rs else None


def feasible(c: dict, ref: dict) -> tuple[bool, list[str]]:
    why = []
    if c.get("dev_abort"):
        why.append(f"dev abort: {c['dev_abort']}")
    if c["chrf"] < ref["chrf"] - 0.5:
        why.append(f"chrF {c['chrf']:.2f} < {ref['chrf']:.2f} - 0.5")
    if c.get("flip_rate") is not None and ref.get("flip_rate") is not None and c["flip_rate"] > ref["flip_rate"] + 1e-12:
        why.append(f"flips {c['flip_rate']:.4f} > {ref['flip_rate']:.4f}")
    if c.get("entity_recall") is not None and ref.get("entity_recall") is not None and c["entity_recall"] < ref["entity_recall"] - 0.01:
        why.append(f"entity recall {c['entity_recall']:.4f} < {ref['entity_recall']:.4f} - 0.01")
    if c.get("utmos") is not None and ref.get("utmos") is not None and c["utmos"] < ref["utmos"] - 0.05:
        why.append(f"UTMOS {c['utmos']:.3f} < {ref['utmos']:.3f} - 0.05")
    if c.get("n_noise") and ref.get("n_noise") and c["noise_only_with_words"] > ref["noise_only_with_words"]:
        why.append(f"noise-only with words {c['noise_only_with_words']} > {ref['noise_only_with_words']}")
    return not why, why


def rank(cands: list[dict], ref: dict) -> list[dict]:
    out = []
    for c in cands:
        ok, why = feasible(c, ref)
        e = dict(name=c["name"], run=c.get("run"), update=c.get("update"), ckpt=c.get("ckpt"), adapter=c.get("adapter"),
                 scale=c.get("scale", 1.0), temp_text=c.get("temp_text"), feasible=ok, why_not=why,
                 l3_s=c.get("l3_s"), end_offset_s=c.get("end_offset_s"), first_word_s=c.get("first_word_s"),
                 audio_end_offset_s=c.get("audio_end_offset_s"), audio_first_s=c.get("audio_first_s"),
                 chrf=c.get("chrf"), flip_rate=c.get("flip_rate"), entity_recall=c.get("entity_recall"),
                 utmos=c.get("utmos"), noise_only_with_words=c.get("noise_only_with_words"),
                 timing_agreement=agreement(c, ref))
        out.append(e)
    feas = [e for e in out if e["feasible"]]
    feas.sort(key=lambda e: (round(e["l3_s"] if e["l3_s"] is not None else 99, 2),
                             e["end_offset_s"] if e["end_offset_s"] is not None else 99))
    feas.sort(key=preference_key)            # stable: agreeing audio/text timing first, then the lag order
    return feas + [e for e in out if not e["feasible"]]


def cmd_sweep(a) -> int:
    ref = latest(a.ref)
    if ref is None:
        raise SystemExit(f"no dev row named {a.ref} in logs/rl_dev.jsonl")
    cands = []
    for run in a.runs.split(","):
        rs = [r for r in dev_rows() if r.get("run") == run and r.get("update") == a.update]
        tr = ROOT / "logs" / f"rl_train_{run}.jsonl"
        tripped = any(json.loads(x).get("abort") for x in tr.read_text(encoding="utf-8").splitlines() if x.strip()) if tr.is_file() else True
        if not rs:
            continue
        c = dict(rs[-1])
        if tripped and not c.get("dev_abort"):
            c["dev_abort"] = "train abort rule tripped during the sweep"
        cands.append(c)
    ranked = rank(cands, ref)
    tripped_all = all(e["why_not"] and any("abort" in w for w in e["why_not"]) for e in ranked) if ranked else True
    if ranked and ranked[0]["feasible"]:
        pick = dict(run=ranked[0]["run"], rule="selection rule (SPEC 11)", continue_run=True)
    elif tripped_all:
        pick = dict(run=None, lr=1e-6, rule="both tripped an abort criterion -> LR 1e-6 (SPEC 9)", continue_run=False)
    else:
        not_tripped = [e for e in ranked if not any("abort" in w for w in e["why_not"])]
        lo = min(not_tripped, key=lambda e: float(e["run"].replace("lr", "")))
        pick = dict(run=lo["run"], rule="no sweep run feasible, none tripped: the smaller LR continues (conservative; "
                                         "flagged for the user)", continue_run=True, flagged=True)
    res = dict(ref=a.ref, update=a.update, pick=pick, ranked=ranked)
    write_json(ROOT / "configs" / "sweep_pick.json", res)
    log("SWEEP PICK " + json.dumps(pick))
    for e in ranked:
        log(f"  {e['name']}: feasible={e['feasible']} l3 {e['l3_s']} end {e['end_offset_s']} audio_end {e['audio_end_offset_s']} "
            f"chrF {e['chrf']:.2f} flips {e['flip_rate']} ent {e['entity_recall']} {e['why_not']}")
    return 0


def cmd_final(a) -> int:
    ref = latest(a.ref)
    if ref is None:
        raise SystemExit(f"no dev row named {a.ref}")
    rows = [r for r in dev_rows() if r.get("ref") == a.ref and r.get("name") != a.ref and r.get("n_noise")]
    if a.stage == "variants":
        rows = [r for r in rows if str(r.get("name", "")).startswith("sel_")]
    else:
        rows = [r for r in rows if not str(r.get("name", "")).startswith("sel_")]
    seen = {}
    for r in rows:
        seen[r["name"]] = r
    ranked = rank(list(seen.values()), ref)
    pick = ranked[0] if ranked and ranked[0]["feasible"] else None
    res = dict(ref=a.ref, ref_row={k: ref.get(k) for k in ("chrf", "l3_s", "end_offset_s", "audio_end_offset_s", "first_word_s",
                                                         "audio_first_s", "flip_rate", "entity_recall", "utmos",
                                                         "noise_only_with_words")},
               stage=a.stage, pick=pick, submit="RL pick" if pick else "v9_best (no feasible RL checkpoint, SPEC 11)",
               ranked=ranked)
    out = ROOT / "configs" / ("selection.json" if a.stage == "variants" else "selection_checkpoints.json")
    write_json(out, res)
    log(f"SELECT[{a.stage}] -> {pick['name'] if pick else 'v9_best'}; {len([e for e in ranked if e['feasible']])}/{len(ranked)} feasible")
    for e in ranked[:12]:
        ag = e["timing_agreement"]
        log(f"  {e['name']}: feas={e['feasible']} l3 {e['l3_s']} end {e['end_offset_s']} (audio {e['audio_end_offset_s']}) "
            f"text gain {ag['end']['text_improvement_s']} audio gain {ag['end']['audio_improvement_s']} "
            f"flag={ag['flag']} chrF {e['chrf']:.2f} utmos {e['utmos']} {e['why_not'][:2]}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sweep", "final"])
    ap.add_argument("--runs", default="")
    ap.add_argument("--update", type=int, default=25)
    ap.add_argument("--ref", default="v9_best")
    ap.add_argument("--stage", default="checkpoints", choices=["checkpoints", "variants"])
    a = ap.parse_args(argv)
    return cmd_sweep(a) if a.cmd == "sweep" else cmd_final(a)


if __name__ == "__main__":
    sys.exit(main())
