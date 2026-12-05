"""Probe (SPEC section 8): no training. Decisions are made by the rules below and written, with their
evidence, to configs/probe_decisions.json (the trainer reads G, temp_text, beta_r1, q_thres, weights).

200 RL clips stratified by real/synthetic x duration tercile x negation; 8 sampled rollouts each (current
settings, noise prepend as in training) + 1 greedy rollout on the same input.

  G          > 70 % of negated clips' G=4 groups flat on R2 -> G = 6 (7 clips / update), else 4
  temp_text  > 50 % of G=4 groups flat on R1 -> +0.1, re-probe 50 clips; still > 50 % -> +0.2 (max)
  R1 beta    beta in {1, 2}: mean within-group Spearman(sum R1, start) and (sum R1, end offset); the more
             negative wins, provided its within-group Spearman with R4 is >= 0
  q_thres    20th percentile of R4 over all probe rollouts
  weights    grid R1{.5,1,1.5} x R2{.5,1,2} x R3{.25,.5,1} x R4{.25,.5,1} x R5{.15,.3,.6}: best-of-8 per group
             by total reward; feasible = chrF++ >= greedy - 0.5, negation errors <= greedy, entity recall >=
             greedy - 0.01; minimise mean end offset + 0.5 mean max(0, start - 4.5); tie -> closest to the
             target advantage shares
  go/no-go   no feasible weight set beats greedy on that objective -> go = false (stop and report)
  explore    clips with greedy start > 6 s: share with >= 1 rollout starting >= 1 s earlier; < 50 % ->
             report, and one more temp_text step if not already at +0.2

    python -m rl.probe [--clips 200] [--rollouts 8]
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import ROOT, log, read_jsonl, scratch, write_json, write_jsonl

TARGET_SHARES = dict(R1=0.35, R2=0.25, R3=0.20, R4=0.15, R5=0.05)
GRID = dict(R1=(0.5, 1.0, 1.5), R2=(0.5, 1.0, 2.0), R3=(0.25, 0.5, 1.0), R4=(0.25, 0.5, 1.0), R5=(0.15, 0.3, 0.6))
PRE_W = 0.5
G_BASE = 4


def stratified(clips: list[dict], n: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for c in clips:
        by[c["stratum"]].append(c)
    out = []
    tot = len(clips)
    keys = sorted(by)
    quota = {k: max(1, round(n * len(by[k]) / tot)) for k in keys}
    while sum(quota.values()) > n:
        quota[max(quota, key=quota.get)] -= 1
    while sum(quota.values()) < n:
        quota[max(keys, key=lambda k: len(by[k]) - quota[k])] += 1
    for k in keys:
        idx = rng.choice(len(by[k]), min(quota[k], len(by[k])), replace=False)
        out += [by[k][i] for i in idx]
    return out


def _spearman(x, y):
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return None
    return float(spearmanr(x[ok], y[ok]).correlation)


def _sum(r, t):
    return sum(v for _, v in r["terms"][t] if v is not None)


def total_reward(r, w) -> float:
    n_r1 = max(1, len(r["terms"]["R1"]))
    return (w["R1"] * _sum(r, "R1") / n_r1 + w["R2"] * _sum(r, "R2") + w["R3"] * _sum(r, "R3")
            + w["R4"] * _sum(r, "R4") + w["R5"] * _sum(r, "R5") + PRE_W * _sum(r, "pre") + r["guards"])


def objective(ms: list[dict]) -> float:
    end = [m["end_offset_s"] for m in ms if m["end_offset_s"] is not None]
    st = [max(0.0, m["first_word_s"] - 4.5) for m in ms if m["first_word_s"] is not None]
    return (np.mean(end) if end else 99.0) + 0.5 * (np.mean(st) if st else 99.0)


def quality(ms: list[dict]) -> dict:
    def mean(k):
        v = [m[k] for m in ms if m.get(k) is not None]
        return float(np.mean(v)) if v else None
    return dict(chrf_pp=100 * (mean("chrf_pp") or 0.0), neg_err=mean("neg_err"), ent_recall=mean("ent_recall"),
                end_offset_s=mean("end_offset_s"), first_word_s=mean("first_word_s"), len_ratio=mean("len_ratio"),
                long_pauses=mean("long_pauses"), lag_s=mean("lag_s"), objective=objective(ms))


class Prober:
    def __init__(self, model_dir, B=40, seed=20261204):
        from .gen import load_model_folder
        from .p1 import gen_overrides
        from .rollout import Noise
        self.info, self.lm, self.mimi, self.tok = load_model_folder(model_dir)
        self.lm.eval()
        cfg = dict(self.info.lm_gen_config)
        cfg.update(gen_overrides(cfg))
        self.base_cfg = cfg
        self.B, self.seed = B, seed
        self.noise = Noise()

    def run(self, clips, n_roll, temp_text, greedy=True, tag="main"):
        """-> list of dicts {clip, rollouts: [...], greedy: rollout}."""
        from .gen import RecordingGenerator
        from .rollout import generate_groups, prepare_clips
        rng = np.random.default_rng([self.seed, 77])
        prep = prepare_clips(clips, self.noise, rng)
        cfg = dict(self.base_cfg, temp_text=temp_text)
        per = max(1, self.B // n_roll)
        gen = RecordingGenerator(self.info, self.lm, self.mimi, self.tok, self.B, cfg, persistent=False)
        out = []
        t0 = time.time()
        for i in range(0, len(prep), per):
            gs = generate_groups(gen, prep[i:i + per], n_roll, seed=self.seed + 31 * i)
            out += [dict(clip=g[0]["clip"], noise=g[0]["noise"], rollouts=g) for g in gs]
            if (i // per) % 5 == 0:
                log(f"  probe[{tag}] {min(len(prep), i + per)}/{len(prep)} clips ({time.time() - t0:.0f}s)")
        del gen
        if greedy:
            gcfg = dict(self.base_cfg, temp=0.0, temp_text=0.0)
            gg = RecordingGenerator(self.info, self.lm, self.mimi, self.tok, self.B, gcfg, persistent=False)
            for i in range(0, len(prep), self.B):
                gs = generate_groups(gg, prep[i:i + self.B], 1, seed=self.seed)
                for j, g in enumerate(gs):
                    out[i + j]["greedy"] = g[0]
            del gg
        return out


def score(groups, beta=1, q_thres=None, key="reward"):
    from .rewards import score_rollout
    for g in groups:
        for r in g["rollouts"] + ([g["greedy"]] if g.get("greedy") else []):
            r[key] = score_rollout(r["clip"], r["words"], beta=beta, q_thres=q_thres)


def flat_frac(groups, term, G=G_BASE, only=None):
    from .rewards import is_flat
    sel = [g for g in groups if only is None or only(g)]
    if not sel:
        return None
    n = 0
    for g in sel:
        vals = [r["reward"]["terms"][term] for r in g["rollouts"][:G]]
        if vals[0]:
            n += is_flat(vals)
    return n / len(sel)


def decide(main_groups, model: Prober | None, temp_text0: float, reprobe=None) -> dict:
    ev, dec = {}, {}
    # G
    f_r2 = flat_frac(main_groups, "R2", only=lambda g: g["clip"]["has_negation"])
    dec["G"] = 6 if (f_r2 is not None and f_r2 > 0.7) else 4
    ev["G"] = dict(flat_r2_negated_G4=f_r2, rule="> 0.7 -> 6")
    # temp_text
    f_r1 = flat_frac(main_groups, "R1")
    temp, steps = temp_text0, []
    groups_final = main_groups
    if f_r1 is not None and f_r1 > 0.5 and reprobe is not None:
        for inc in (0.1, 0.2):
            g2 = reprobe(temp_text0 + inc)
            f2 = flat_frac(g2, "R1")
            steps.append(dict(temp_text=temp_text0 + inc, flat_r1=f2))
            temp, groups_final = temp_text0 + inc, g2
            if f2 is None or f2 <= 0.5:
                break
    ev["temp_text"] = dict(flat_r1_G4=f_r1, steps=steps, rule="> 0.5 flat -> +0.1, re-probe 50; still -> +0.2")
    dec["temp_text"] = round(temp, 3)
    # R1 beta
    bet = {}
    for beta in (1, 2):
        key = f"r1b{beta}"
        s_start, s_end, s_r4 = [], [], []
        for g in groups_final:
            rs = g["rollouts"]
            r1 = [sum(v for _, v in r[key]["terms"]["R1"] if v is not None) for r in rs]
            st = [r["reward"]["metrics"]["first_word_s"] for r in rs]
            en = [r["reward"]["metrics"]["end_offset_s"] for r in rs]
            r4 = [r["reward"]["terms"]["R4"][0][1] for r in rs]
            for acc, y in ((s_start, st), (s_end, en), (s_r4, r4)):
                rho = _spearman(r1, [np.nan if v is None else v for v in y])
                if rho is not None:
                    acc.append(rho)
        bet[beta] = dict(start=float(np.mean(s_start)) if s_start else None, end=float(np.mean(s_end)) if s_end else None,
                         r4=float(np.mean(s_r4)) if s_r4 else None)
        bet[beta]["latency"] = np.mean([x for x in (bet[beta]["start"], bet[beta]["end"]) if x is not None] or [0.0])
    ok = [b for b in (1, 2) if bet[b]["r4"] is not None and bet[b]["r4"] >= 0]
    dec["beta_r1"] = min(ok, key=lambda b: bet[b]["latency"]) if ok else 1
    ev["beta_r1"] = dict(spearman=bet, eligible=ok)
    # q_thres
    if dec["beta_r1"] == 2:
        for g in groups_final:
            for r in g["rollouts"] + ([g["greedy"]] if g.get("greedy") else []):
                r["reward"] = r["r1b2"]
    r4_all = [r["reward"]["terms"]["R4"][0][1] for g in groups_final for r in g["rollouts"]]
    dec["q_thres"] = float(np.percentile(r4_all, 20))
    ev["q_thres"] = dict(n=len(r4_all), p20=dec["q_thres"], mean=float(np.mean(r4_all)))
    # weights grid (R5 gated with q_thres)
    from .rewards import score_rollout
    for g in groups_final:
        for r in g["rollouts"]:
            r["gated"] = score_rollout(r["clip"], r["words"], beta=dec["beta_r1"], q_thres=dec["q_thres"])
    greedy_m = [g["greedy"]["reward"]["metrics"] for g in groups_final if g.get("greedy")]
    gq = quality(greedy_m)
    rows = []
    for combo in itertools.product(*GRID.values()):
        w = dict(zip(GRID.keys(), combo))
        best = [max(g["rollouts"], key=lambda r: total_reward(r["gated"], w))["gated"]["metrics"] for g in groups_final]
        q = quality(best)
        feas = (q["chrf_pp"] >= gq["chrf_pp"] - 0.5 and (q["neg_err"] or 0) <= (gq["neg_err"] or 0)
                and (q["ent_recall"] is None or gq["ent_recall"] is None or q["ent_recall"] >= gq["ent_recall"] - 0.01))
        rows.append(dict(weights=w, feasible=bool(feas), **q))
    feas = [r for r in rows if r["feasible"]]
    go = bool(feas) and bool(min(r["objective"] for r in feas) < gq["objective"])
    if feas:
        bestobj = min(r["objective"] for r in feas)
        ties = [r for r in feas if r["objective"] <= bestobj + 1e-3]
        if len(ties) > 1:
            from .advantages import compute
            for r in ties:
                groups4 = [[x["gated"] for x in g["rollouts"][:G_BASE]] for g in groups_final]
                _, st = compute(groups4, dict(r["weights"], pre=PRE_W))
                sh = st["adv_share"]
                tot = sum(sh[k] for k in TARGET_SHARES) or 1.0
                r["share_dist"] = sum(abs(sh[k] / tot - v) for k, v in TARGET_SHARES.items())
            pick = min(ties, key=lambda r: r["share_dist"])
        else:
            pick = ties[0]
        dec["weights"] = dict(pick["weights"], pre=PRE_W)
    else:
        pick = None
        dec["weights"] = None
    dec["go"] = go
    ev["weights"] = dict(greedy=gq, picked=pick, n_feasible=len(feas), n_grid=len(rows),
                         top5=sorted(feas, key=lambda r: r["objective"])[:5])
    # exploration
    late = [g for g in groups_final if g.get("greedy") and (g["greedy"]["reward"]["metrics"]["first_word_s"] or 0) > 6.0]
    hit = sum(1 for g in late if any((r["reward"]["metrics"]["first_word_s"] or 99) <= g["greedy"]["reward"]["metrics"]["first_word_s"] - 1.0
                                     for r in g["rollouts"]))
    ev["exploration"] = dict(n_late=len(late), share_earlier_1s=(hit / len(late)) if late else None)
    # reports
    ev["zero_var_frac_G4"] = {t: flat_frac(groups_final, t) for t in ("R1", "R2", "R3", "R4", "R5", "pre")}
    bo8 = [max(g["rollouts"], key=lambda r: total_reward(r["gated"], dec["weights"] or dict(R1=1, R2=1, R3=.5, R4=.5, R5=.3)))["gated"]["metrics"]
           for g in groups_final]
    ev["best_of_8_vs_greedy"] = dict(best_of_8=quality(bo8), greedy=gq)
    spread = [np.ptp([r["reward"]["metrics"]["first_word_s"] for r in g["rollouts"] if r["reward"]["metrics"]["first_word_s"] is not None] or [0])
              for g in groups_final]
    ev["start_spread_s"] = dict(mean=float(np.mean(spread)), median=float(np.median(spread)))
    return dict(decisions=dec, evidence=ev)


def _plain(x):
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return str(x)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(scratch() / "models" / "v2_best"))
    ap.add_argument("--clips", type=int, default=200)
    ap.add_argument("--rollouts", type=int, default=8)
    ap.add_argument("--reprobe-clips", type=int, default=50)
    ap.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "20261204")))
    a = ap.parse_args(argv)
    from .rollout import load_clips
    t0 = time.time()
    clips = load_clips()
    pick = stratified(clips, a.clips, a.seed)
    pr = Prober(a.model_dir, seed=a.seed)
    tt0 = float(pr.base_cfg.get("temp_text", 0.8))
    log(f"probe: {len(pick)} clips x {a.rollouts} rollouts + greedy, gen {pr.base_cfg}")
    groups = pr.run(pick, a.rollouts, tt0, tag="main")
    score(groups, beta=1)
    score(groups, beta=2, key="r1b2")
    score(groups, beta=1, key="r1b1")

    def reprobe(tt):
        sub = stratified(pick, a.reprobe_clips, a.seed + 1)
        gs = pr.run(sub, a.rollouts, tt, greedy=False, tag=f"temp_text {tt:.2f}")
        by = {g["clip"]["id"]: g for g in groups}
        for g in gs:
            g["greedy"] = by[g["clip"]["id"]]["greedy"]
        score(gs, beta=1)
        score(gs, beta=2, key="r1b2")
        score(gs, beta=1, key="r1b1")
        return gs
    res = decide(groups, pr, tt0, reprobe)
    ex = res["evidence"]["exploration"]["share_earlier_1s"]
    if ex is not None and ex < 0.5 and res["decisions"]["temp_text"] < tt0 + 0.2 - 1e-9:
        res["evidence"]["exploration"]["note"] = "< 50 %: one more temp_text step (SPEC 8)"
        res["decisions"]["temp_text"] = round(res["decisions"]["temp_text"] + 0.1, 3)
    res["decisions"].update(base_temp_text=tt0, gen_config=pr.base_cfg, clips=len(pick), rollouts=a.rollouts,
                            seconds=time.time() - t0)
    out = json.loads(json.dumps(dict(res["decisions"], evidence=res["evidence"]), default=_plain))
    assert isinstance(out["go"], bool)
    write_json(ROOT / "configs" / "probe_decisions.json", out)
    write_jsonl(scratch() / "probe" / "probe_rollouts_summary.jsonl",
                [dict(id=g["clip"]["id"], noise=g["noise"], greedy=g["greedy"]["reward"]["metrics"],
                      rollouts=[r["reward"]["metrics"] for r in g["rollouts"]]) for g in groups])
    d = res["decisions"]
    log("PROBE " + json.dumps({k: d[k] for k in ("go", "G", "temp_text", "beta_r1", "q_thres", "weights")}))
    print(f"{'PASS' if d['go'] else 'FAIL'}: probe | go={d['go']} G={d['G']} temp_text={d['temp_text']} beta_r1={d['beta_r1']} "
          f"q_thres={d['q_thres']:.3f} weights={d['weights']}", flush=True)
    return 0 if d["go"] else 2


if __name__ == "__main__":
    sys.exit(main())
