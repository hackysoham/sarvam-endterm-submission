"""Ship 2 cluster gate (SPEC section 7): P2 log-prob parity, P3 zero update, P5 timing (P4 = pytest).

    python -m rl.smoke --out-dir tests

One process, one model load: the trainer (v2_best + RL LoRA, B = 0, so the policy IS v2_best), then
  P2  4 sampled rollouts (one noise-prepended) with logits captured inside the generator (test-only
      hook, no CUDA graphs) vs the trainer's teacher-forced log-probs on the recorded tokens:
      mean |delta| < 0.02 nats (text), < 0.05 (audio); plus 4 greedy rollouts: teacher-forced argmax ==
      the recorded token on >= 99 % of action positions (text and audio separately).
  P3  one full update with LR = 0 and an independent no-grad old-log-prob pass: LoRA weights unchanged,
      max |log r| < 1e-3 (ratio = 1.000), audio KL < 1e-6 (adapter on == off while B = 0), loss finite.
  P5  two more LR = 0 updates: seconds per update split into generation / old-logprob / ref-logprob /
      backward / reward, peak GPU memory, and updates that fit before DEADLINE_MAIN.
Each test writes <out-dir>/<name>.json and prints PASS:/FAIL: lines.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from .common import ROOT, log, parse_deadline, read_jsonl, scratch, write_json

P2_TEXT_TOL, P2_AUDIO_TOL, P2_ARGMAX = 0.02, 0.05, 0.99


def _line(ok: bool, name: str, detail: str) -> str:
    s = f"{'PASS' if ok else 'FAIL'}: {name} | {detail}"
    print(s, flush=True)
    return s


def lora_reach(tr, out_dir: Path) -> bool:
    """Every RL LoRA factor must receive a gradient from the teacher-forced loss (catches modules that
    moshi calls through a fused kernel bypassing forward()). B is restored to zero afterwards."""
    import torch
    from . import policy
    from .logprob import build_delayed_inputs, teacher_forced_logits
    S = 24
    g = torch.Generator(device="cpu").manual_seed(0)
    text = torch.randint(4, 1000, (1, S), generator=g).to(tr.dev)
    audio = torch.randint(0, 2000, (1, 16, S), generator=g).to(tr.dev)
    inc = torch.randint(0, 2000, (1, 16, S), generator=g).to(tr.dev)
    X, Y = build_delayed_inputs(text, audio, inc, tr.lm.delays, tr.lm.text_initial_token_id, tr.lm.initial_token_id)
    Bs = [m.rl_lora_B for _, m in policy.lora_modules(tr.lm)]
    with torch.no_grad():
        for b in Bs:
            b.normal_(std=1e-3)
    try:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            tl, al = teacher_forced_logits(tr.lm, X, Y, tr.cond)
        (tl.float().logsumexp(-1).mean() + al.float().logsumexp(-1).mean()).backward()
        n_ok = sum(1 for p in tr.params if p.grad is not None and p.grad.abs().sum() > 0)
    finally:
        with torch.no_grad():
            for b in Bs:
                b.zero_()
        for p in tr.params:
            p.grad = None
    ok = n_ok == len(tr.params)
    kinds = sorted({type(m).__name__ for _, m in policy.lora_modules(tr.lm)})
    write_json(out_dir / "lora_reach.json", {"pass": ok, "with_grad": n_ok, "params": len(tr.params), "classes": kinds})
    _line(ok, "lora_reach", f"{n_ok}/{len(tr.params)} LoRA factors get a gradient ({len(tr.lora_names)} modules, {kinds})")
    return ok


def p2(tr, out_dir: Path) -> bool:
    import torch
    from .gen import RecordingGenerator
    from .logprob import action_mask, teacher_forced_logits, build_delayed_inputs, teacher_forced_logprobs
    from .rollout import prepare_clips
    clips = read_jsonl(ROOT / "data" / "rl_clips.jsonl")
    rng = np.random.default_rng(7)
    pick = [clips[i] for i in rng.choice(len(clips), 4, replace=False)]
    pick = sorted(pick, key=lambda c: c["duration"])[:4]

    class Forced:                              # first clip always noise-prepended (covers the shift)
        def __init__(self, n):
            self.n, self.i = n, 0

        def plan(self, r):
            self.i += 1
            return dict(seconds=3.0, level_db=15.0, kind="synthetic", colour="pink", seed=900123) if self.i == 1 else None

        def render(self, plan, speech):
            return tr.noise.render(plan, speech)
    prep = prepare_clips(pick, Forced(4), rng)
    wavs = [w for _, w, _ in prep]
    B = tr.generator.B
    delays = list(tr.lm.delays)
    res = {}
    for mode in ("sampled", "greedy"):
        cfg = dict(tr.gen_config)
        if mode == "greedy":
            cfg.update(temp=0.0, temp_text=0.0)
        gen = RecordingGenerator(tr.info, tr.lm, tr.mimi, tr.tok, B, cfg, capture_logprobs=(mode == "sampled"),
                                 persistent=False)
        outs = gen.run(wavs, seed=4242)
        dt, da, agree_t, agree_a, n_t, n_a, outside = [], [], 0, 0, 0, 0, 0
        for o in outs:
            s = o["steps"]
            text = torch.from_numpy(o["text"].astype(np.int64))[None].to(tr.dev)
            audio = torch.from_numpy(o["audio"].astype(np.int64))[None].to(tr.dev)
            inc = torch.from_numpy(o["in_codes"].astype(np.int64))[None].to(tr.dev)
            tm, am = action_mask(torch.tensor([s], device=tr.dev), s, delays)
            with torch.no_grad():
                if mode == "sampled":
                    lp_t, lp_a, _, _, ot, oa = teacher_forced_logprobs(tr.lm, text, audio, inc, cfg, cond=tr.cond,
                                                                       with_outside=True)
                    gt = torch.from_numpy(np.asarray(o["gen_lp_text"]))[None].to(tr.dev)
                    ga = torch.from_numpy(np.asarray(o["gen_lp_audio"]))[None].to(tr.dev)
                    dt.append(float(((lp_t - gt).abs() * tm).sum() / tm.sum()))
                    da.append(float(((lp_a - ga).abs() * am).sum() / am.sum()))
                    outside += int((ot & tm).sum() + (oa & am).sum())
                else:
                    X, Y = build_delayed_inputs(text, audio, inc, delays, tr.lm.text_initial_token_id,
                                                tr.lm.initial_token_id)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        tl, al = teacher_forced_logits(tr.lm, X, Y, tr.cond)
                    agree_t += int(((tl.argmax(-1) == text) & tm).sum())
                    agree_a += int(((al.argmax(-1) == audio) & am).sum())
                    n_t += int(tm.sum())
                    n_a += int(am.sum())
        if mode == "sampled":
            res["sampled"] = dict(mean_abs_text=float(np.mean(dt)), mean_abs_audio=float(np.mean(da)),
                                  per_rollout_text=dt, per_rollout_audio=da, topk_outside=outside,
                                  stops=[o["stop"] for o in outs], steps=[o["steps"] for o in outs])
        else:
            res["greedy"] = dict(argmax_text=agree_t / max(1, n_t), argmax_audio=agree_a / max(1, n_a),
                                 n_text=n_t, n_audio=n_a, stops=[o["stop"] for o in outs])
        del gen
        torch.cuda.empty_cache()
    res["clips"] = [dict(id=c["id"], duration=c["duration"], prepend_s=c.get("prepend_s", 0.0)) for c, _, _ in prep]
    res["gen_config"] = tr.gen_config
    s, g = res["sampled"], res["greedy"]
    ok = (s["mean_abs_text"] < P2_TEXT_TOL and s["mean_abs_audio"] < P2_AUDIO_TOL
          and g["argmax_text"] >= P2_ARGMAX and g["argmax_audio"] >= P2_ARGMAX)
    res["pass"] = ok
    write_json(out_dir / "P2.json", res)
    _line(ok, "P2", f"|dlogp| text {s['mean_abs_text']:.4f} (<{P2_TEXT_TOL}) audio {s['mean_abs_audio']:.4f} "
          f"(<{P2_AUDIO_TOL}); greedy argmax text {g['argmax_text']:.4f} audio {g['argmax_audio']:.4f} (>={P2_ARGMAX}); "
          f"top-k outside {s['topk_outside']}; noise clip prepend {res['clips'][0]['prepend_s']:.1f}s")
    return ok


def p3_p5(tr, out_dir: Path, n_timing: int = 2) -> tuple[bool, bool]:
    import torch
    for pg in tr.opt.param_groups:
        pg["lr"] = 0.0
    tr.base_lr = 0.0
    tr.old_pass = True
    before = [p.detach().clone() for p in tr.params]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    m, _ = tr.step()
    m["wall_s"] = time.time() - t0
    unchanged = all(torch.equal(a, p.detach()) for a, p in zip(before, tr.params))
    pol = m.get("policy") or {}
    ok3 = bool(unchanged and pol and pol["ratio_logdev_max"] < 1e-3 and abs(pol["kl_audio"]) < 1e-6
               and np.isfinite(pol["pg"]) and m["groups_kept"] > 0)
    write_json(out_dir / "P3.json", dict(**{"pass": ok3}, weights_unchanged=unchanged, update=m))
    _line(ok3, "P3", f"weights unchanged {unchanged}, max|log r| {pol.get('ratio_logdev_max', float('nan')):.2e}, "
          f"ratio_mean {pol.get('ratio_mean', float('nan')):.6f}, KL {pol.get('kl_audio', float('nan')):.2e}, "
          f"pg {pol.get('pg', float('nan')):.4g}, groups kept {m['groups_kept']}/{m['groups_drawn']}")
    tr.update += 1
    rows = [m]
    tr.old_pass = False                       # the real runs use the detached old log-probs (1 pass)
    for _ in range(n_timing):
        t0 = time.time()
        mm, _ = tr.step()
        mm["wall_s"] = time.time() - t0
        rows.append(mm)
        tr.update += 1
    timed = rows[1:]
    perf = {k: float(np.median([r["perf"][k] for r in timed])) for k in timed[0]["perf"]}
    wall = float(np.median([r["wall_s"] for r in timed]))
    peak = torch.cuda.max_memory_allocated() / 2**30
    left = parse_deadline(os.environ.get("DEADLINE_MAIN")) - time.time() if os.environ.get("DEADLINE_MAIN") else None
    res = dict(per_update_s=wall, perf=perf, peak_gpu_gb=peak, rollouts=[r.get("rollout") for r in rows],
               zero_var=[r.get("zero_var_frac") for r in rows], groups=[(r["groups_kept"], r["groups_drawn"]) for r in rows],
               reward=[r.get("reward") for r in rows], adv_share=[r.get("adv_share") for r in rows],
               policy=[r.get("policy") for r in rows], updates_until_main_deadline=(left / wall) if left else None,
               G=tr.G, clips=tr.n_clips, micro=tr.micro)
    ok5 = bool(np.isfinite(wall) and peak < 79)
    res["pass"] = ok5
    write_json(out_dir / "P5.json", res)
    _line(ok5, "P5", f"{wall:.0f} s/update = gen {perf['gen_s']:.0f} + ref {perf['reflp_s']:.0f} + bwd {perf['bwd_s']:.0f} "
          f"+ reward {perf['reward_s']:.1f} (+ old {perf['oldlp_s']:.0f}); peak {peak:.1f} GB; "
          f"~{(res['updates_until_main_deadline'] or 0):.0f} updates fit before DEADLINE_MAIN")
    return ok3, ok5


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "tests"))
    ap.add_argument("--model-dir", default=str(scratch() / "models" / "v2_best"))
    ap.add_argument("--only", default="P2,P3,P5")
    a = ap.parse_args(argv)
    from .train import build_trainer
    ns = argparse.Namespace(model_dir=a.model_dir, run_dir=str(scratch() / "runs" / "smoke"), lr=0.0,
                            seed=int(os.environ.get("SEED", "20261204")), G=0, clips=0,
                            micro=int(os.environ.get("RL_MICRO", "4")), beta_audio=0.02,
                            text_only=os.environ.get("RL_TEXT_ONLY", "0") == "1", old_pass=True)
    out = Path(a.out_dir)
    t0 = time.time()
    tr = build_trainer(ns)
    log(f"trainer ready in {time.time() - t0:.0f}s: {len(tr.lora_names)} LoRA modules, gen {tr.gen_config}, "
        f"B={tr.generator.B}, cond={'yes' if tr.cond[0] is not None or tr.cond[1] is not None else 'none'}")
    write_json(out / "lora_modules.json", dict(n=len(tr.lora_names), names=tr.lora_names))
    ok = lora_reach(tr, out)
    only = set(a.only.split(","))
    if "P2" in only:
        ok &= p2(tr, out)
    if only & {"P3", "P5"}:
        o3, o5 = p3_p5(tr, out)
        ok &= o3 and o5
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
