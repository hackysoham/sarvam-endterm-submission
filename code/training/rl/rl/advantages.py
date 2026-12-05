"""Advantages (SPEC section 5): critic-free GRPO, Dr. GRPO batch-std scaling, Hibiki-Zero credit.

groups = [[reward(rollout) for rollout in group] for group in batch]   (rewards.score_rollout dicts)

  1. per term and checkpoint: subtract the group mean over rollouts where the term has a value
  2. divide each term by the std of its centred values over the whole batch (floors below), never
     the group std
  3. c(k, i) = sum_term w_term * z(k, term, i); R1's weight is divided by the clip's checkpoints;
     raw guards are added to the final checkpoint afterwards
  4. a token sampled at step s (time t_s = step_time(s)) gets A_s = sum of c(k, i) over checkpoints
     with tau_k >= t_s; the final checkpoint (tau = inf) always counts
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .rewards import TERMS, is_flat

FLOORS = dict(R1=0.02, R2=0.1, R3=0.05, R4=0.01, R5=0.1, pre=0.5)
DEFAULT_WEIGHTS = dict(R1=1.0, R2=1.0, R3=0.5, R4=0.5, R5=0.3, pre=0.5)


def select_groups(groups: Sequence[Sequence[dict]], keep: int = 8) -> tuple[list[int], dict]:
    """Dynamic sampling: indices of up to `keep` groups not flat on every term; zero-variance stats."""
    flat = {t: 0 for t in TERMS}
    present = {t: 0 for t in TERMS}
    kept, n_flat = [], 0
    for gi, g in enumerate(groups):
        all_flat = True
        for t in TERMS:
            vals = [r["terms"][t] for r in g]
            if not vals[0]:
                continue
            present[t] += 1
            f = is_flat(vals)
            flat[t] += f
            all_flat &= f
        n_flat += all_flat
        if not all_flat and len(kept) < keep:
            kept.append(gi)
    zero_var = {t: (flat[t] / present[t]) if present[t] else None for t in TERMS}
    return kept, dict(zero_var_frac=zero_var, groups_flat=n_flat)


def compute(groups: Sequence[Sequence[dict]], weights: dict | None = None, floors: dict | None = None):
    """-> (per-rollout checkpoint lists [[(tau, c)], ...] grouped like the input, stats).

    The final checkpoint is (inf, c_final + guards)."""
    w = dict(DEFAULT_WEIGHTS, **(weights or {}))
    fl = dict(FLOORS, **(floors or {}))
    centred: dict[str, list] = {t: [] for t in TERMS}          # per group, per rollout, per checkpoint
    for g in groups:
        for t in TERMS:
            n_ck = len(g[0]["terms"][t])
            cg = [[None] * n_ck for _ in g]
            for j in range(n_ck):
                vals = [(i, r["terms"][t][j][1]) for i, r in enumerate(g) if r["terms"][t][j][1] is not None]
                if not vals:
                    continue
                mu = sum(v for _, v in vals) / len(vals)
                for i, v in vals:
                    cg[i][j] = v - mu
            centred[t].append(cg)
    std = {}
    for t in TERMS:
        xs = [x for cg in centred[t] for row in cg for x in row if x is not None]
        s = float(np.std(xs)) if len(xs) > 1 else 0.0
        std[t] = max(s, fl[t])
    out, contrib = [], {t: 0.0 for t in TERMS}
    for gi, g in enumerate(groups):
        n_r1 = max(1, len(g[0]["terms"]["R1"]))
        go = []
        for i, r in enumerate(g):
            acc: dict[float, float] = {}
            for t in TERMS:
                wt = w[t] / (n_r1 if t == "R1" else 1)
                for j, (tau, _) in enumerate(r["terms"][t]):
                    x = centred[t][gi][i][j]
                    if x is None:
                        continue
                    v = wt * x / std[t]
                    acc[tau] = acc.get(tau, 0.0) + v
                    contrib[t] += abs(v)
            acc[math.inf] = acc.get(math.inf, 0.0) + float(r["guards"])
            go.append(sorted(acc.items()))
        out.append(go)
    tot = sum(contrib.values()) or 1.0
    return out, dict(adv_share={t: contrib[t] / tot for t in TERMS}, batch_std=std)


def credit(checkpoints: Sequence[tuple[float, float]], step_times: np.ndarray) -> np.ndarray:
    """A_s = sum of c over checkpoints with tau >= t_s (final, tau = inf, always counts)."""
    taus = np.array([t for t, _ in checkpoints], dtype=np.float64)
    cs = np.array([c for _, c in checkpoints], dtype=np.float64)
    order = np.argsort(taus)
    taus, cs = taus[order], cs[order]
    suffix = np.concatenate([np.cumsum(cs[::-1])[::-1], [0.0]])     # suffix[j] = sum_{m >= j} c_m
    idx = np.searchsorted(taus, np.asarray(step_times, dtype=np.float64), side="left")   # first tau >= t_s
    return suffix[idx]
