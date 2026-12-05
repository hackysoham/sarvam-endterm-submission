"""GRPO-style RL trainer (SPEC sections 3, 5, 6, 9, 10, 12). One H100, everything sequential.

    python -m rl.train --run NAME --updates N --lr LR [--deadline ISO] [--resume] [--zero-check]

Per update: draw clips -> noise plan -> ONE batched generation (clips x G rows, RL LoRA on, LMGen
streaming only inside the run) -> rewards (CPU) -> dynamic sampling (<= 8 non-flat groups, re-draw if < 6)
-> advantages -> per micro-batch: ref log-probs (no grad, adapter off; audio KL) and the teacher-forced
forward with grad -> loss.backward() -> grad-norm clip 1.0 -> AdamW step.

Old log-probs: with 1 pass per batch (SPEC 6 default) the weights do not change between the old and the
new forward, so log pi_old = the same trainer teacher-forced forward, detached (ratio = 1 exactly, the
gradient is the clipped-surrogate gradient). --old-pass recomputes it in a separate no-grad forward
(P3 uses it to check ratio == 1 independently).

Every 25 updates: adapter + optimiser + RNG + data cursor (resumable). Abort rules (SPEC 10) on train
metrics: audio KL > 0.1, text entropy -30 % vs update 0, pad share +-15 points vs update 0, clip
fraction > 0.3 (2-pass only). First trip -> roll back to the last checkpoint, halve LR; second -> stop.
Logs: logs/rl_train_<run>.jsonl (one line per update), run_dir/prompt_manifest.jsonl (G2).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

from .common import ROOT, log, parse_deadline, scratch, seconds_left, write_json

KEEP_GROUPS, MIN_GROUPS, MAX_REDRAWS = 8, 6, 2
CKPT_EVERY = 25
WARMUP = 10


def _env_float(k, d):
    v = os.environ.get(k, "")
    return float(v) if v.strip() else d


def load_decisions() -> dict:
    p = ROOT / "configs" / "probe_decisions.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


class Trainer:
    def __init__(self, model_dir, run_dir: Path, *, lr: float, seed: int, G: int, clips_per_update: int,
                 micro: int, beta_audio: float, text_only: bool, weights: dict, beta_r1: int,
                 q_thres: float | None, gen_overrides: dict, old_pass: bool = False):
        import torch
        from .gen import RecordingGenerator, load_model_folder
        from .logprob import generation_conditions
        from . import policy
        from .p1 import gen_overrides as env_overrides
        from .rollout import ClipOrder, Noise, load_clips
        self.torch = torch
        self.run_dir = Path(run_dir)
        self.info, self.lm, self.mimi, self.tok = load_model_folder(model_dir)
        self.lm.eval()
        self.lora_names = policy.attach(self.lm, seed=seed)
        cfg = dict(self.info.lm_gen_config)
        cfg.update(env_overrides(cfg))
        cfg.update({k: v for k, v in gen_overrides.items() if v is not None})
        self.gen_config = cfg
        self.G, self.n_clips, self.micro = G, clips_per_update, micro
        self.generator = RecordingGenerator(self.info, self.lm, self.mimi, self.tok, clips_per_update * G, cfg,
                                            persistent=False)
        self.cond = generation_conditions(self.lm, self.info.model_type)
        self.params = policy.lora_parameters(self.lm)
        self.opt = torch.optim.AdamW(self.params, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
        self.base_lr, self.lr_factor = lr, 1.0
        self.seed = seed
        self.order = ClipOrder(load_clips(), seed)
        self.noise = Noise()
        self.beta_audio, self.text_only = beta_audio, text_only
        self.weights, self.beta_r1, self.q_thres = weights, beta_r1, q_thres
        self.old_pass = old_pass
        self.update = 0
        self.ref_stats: dict = {}
        self.trips = 0
        self.dev = next(self.lm.parameters()).device

    # ------------------------------------------------------------------ state
    def save(self, tag: str | None = None) -> Path:
        from . import policy
        from .safety import disk_guard
        torch = self.torch
        d = self.run_dir / (tag or f"ckpt_{self.update:05d}")
        disk_guard(self.run_dir, 3 * sum(p.numel() * 4 for p in self.params), label=f"checkpoint {d.name}")
        d.mkdir(parents=True, exist_ok=True)
        policy.save(self.lm, d / "adapter.safetensors", meta=dict(update=self.update, run=self.run_dir.name))
        st = dict(update=self.update, opt=self.opt.state_dict(), cursor=self.order.cursor, lr_factor=self.lr_factor,
                  ref_stats=self.ref_stats, trips=self.trips, torch_rng=torch.get_rng_state(),
                  cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                  np_rng=np.random.get_state(), py_rng=random.getstate(), gen_config=self.gen_config)
        torch.save(st, d / "state.pt.tmp")
        os.replace(d / "state.pt.tmp", d / "state.pt")
        write_json(self.run_dir / "latest.json", dict(ckpt=d.name, update=self.update))
        return d

    def load(self, d: Path) -> None:
        from . import policy
        torch = self.torch
        policy.load(self.lm, d / "adapter.safetensors")
        st = torch.load(d / "state.pt", map_location="cpu", weights_only=False)
        self.opt.load_state_dict(st["opt"])
        self.update, self.order.cursor = st["update"], st["cursor"]
        self.lr_factor, self.ref_stats, self.trips = st["lr_factor"], st["ref_stats"], st["trips"]
        torch.set_rng_state(st["torch_rng"])
        if st.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        np.random.set_state(st["np_rng"])
        random.setstate(st["py_rng"])

    def latest_ckpt(self) -> Path | None:
        p = self.run_dir / "latest.json"
        return self.run_dir / json.loads(p.read_text())["ckpt"] if p.is_file() else None

    # ------------------------------------------------------------------ one update
    def _lr(self) -> float:
        return self.base_lr * self.lr_factor * min(1.0, (self.update + 1) / WARMUP)

    def rollouts(self, rng, seed):
        from . import rewards
        from .advantages import select_groups
        from .rollout import generate_groups, prepare_clips
        groups, prompts = [], []
        t_gen = t_rew = 0.0
        for draw in range(1 + MAX_REDRAWS):
            clips = self.order.draw(self.n_clips)
            prep = prepare_clips(clips, self.noise, rng)
            t0 = time.time()
            gs = generate_groups(self.generator, prep, self.G, seed + 7919 * draw)
            t_gen += time.time() - t0
            t0 = time.time()
            for g in gs:
                for r in g:
                    r["reward"] = rewards.score_rollout(r["clip"], r["words"], beta=self.beta_r1, q_thres=self.q_thres)
            t_rew += time.time() - t0
            groups += gs
            prompts += [dict(id=c["id"], noise=p, reference="en_text", update=self.update, draw=draw)
                        for c, _, p in prep]
            kept, zstats = select_groups([[r["reward"] for r in g] for g in groups], KEEP_GROUPS)
            if len(kept) >= MIN_GROUPS:
                break
        return groups, kept, zstats, prompts, t_gen, t_rew

    def step(self) -> dict:
        torch = self.torch
        from . import advantages
        from .gen import step_time
        from .logprob import action_mask, entropy_topk, teacher_forced_logprobs
        from .loss import rl_loss
        from . import policy
        seed = self.seed * 100003 + self.update
        rng = np.random.default_rng([self.seed, self.update])
        groups, kept, zstats, prompts, t_gen, t_rew = self.rollouts(rng, seed)
        kept_groups = [groups[i] for i in kept]
        rollouts = [r for g in kept_groups for r in g]
        m = dict(update=self.update, groups_drawn=len(groups), groups_kept=len(kept), **zstats)
        if not kept_groups:
            m.update(skipped="all groups flat", perf=dict(gen_s=t_gen, reward_s=t_rew))
            return m, prompts
        ck, astats = advantages.compute([[r["reward"] for r in g] for g in kept_groups], self.weights)
        m.update(astats)
        ckpts = [c for g in ck for c in g]
        delays = list(self.lm.delays)
        dq = int(self.lm.dep_q)
        g = self.gen_config
        for p in self.params:
            p.grad = None
        n_audio_total = 0.0
        S_all = [r["steps"] for r in rollouts]
        for r in rollouts:
            _, am = action_mask(torch.tensor([r["steps"]]), r["steps"], delays, dq)
            n_audio_total += float(am.sum())
        agg = dict(n_text=0.0, n_audio=0.0, kl_sum=0.0, clip_t=0.0, clip_a=0.0, ratio_t_sum=0.0, ratio_a_sum=0.0,
                   pg=0.0, ent_sum=0.0, pad=0.0, ratio_dev_max=0.0, outside_t=0, outside_a=0)
        t_ref = t_old = t_bwd = 0.0
        for i0 in range(0, len(rollouts), self.micro):
            mb = rollouts[i0:i0 + self.micro]
            S = max(r["steps"] for r in mb)
            b = len(mb)
            text = torch.zeros(b, S, dtype=torch.long)
            audio = torch.zeros(b, dq, S, dtype=torch.long)
            inc = torch.zeros(b, mb[0]["in_codes"].shape[0], S, dtype=torch.long)
            adv = torch.zeros(b, S, dtype=torch.float32)
            for j, r in enumerate(mb):
                s = r["steps"]
                text[j, :s] = torch.from_numpy(r["text"].astype(np.int64))
                audio[j, :, :s] = torch.from_numpy(r["audio"].astype(np.int64))
                inc[j, :, :s] = torch.from_numpy(r["in_codes"].astype(np.int64))
                ts = np.array([step_time(x, delays) for x in range(s)])
                adv[j, :s] = torch.from_numpy(advantages.credit(ckpts[i0 + j], ts).astype(np.float32))
            text, audio, inc, adv = (x.to(self.dev) for x in (text, audio, inc, adv))
            steps = torch.tensor([r["steps"] for r in mb], device=self.dev)
            tm, am = action_mask(steps, S, delays, dq)
            # ref / old passes run in the SAME numerics as the policy's grad forward (grad mode + checkpointing,
            # ghost adapter for ref), then are detached: kernel-level bf16 differences never reach ratio or KL
            policy.set_checkpointing(self.lm, True)
            lp_a_ref = None
            if not self.text_only:
                t0 = time.time()
                with torch.enable_grad(), policy.adapter_off(self.lm, ghost=True):
                    _, lp_a_ref, _, _ = teacher_forced_logprobs(self.lm, text, audio, inc, g, cond=self.cond)
                lp_a_ref = lp_a_ref.detach()
                t_ref += time.time() - t0
            lp_t_old = lp_a_old = None
            if self.old_pass:
                t0 = time.time()
                with torch.enable_grad():
                    lp_t_old, lp_a_old, _, _ = teacher_forced_logprobs(self.lm, text, audio, inc, g, cond=self.cond)
                lp_t_old, lp_a_old = lp_t_old.detach(), lp_a_old.detach()
                t_old += time.time() - t0
            t0 = time.time()
            try:
                lp_t, lp_a, tl, _, out_t, out_a = teacher_forced_logprobs(self.lm, text, audio, inc, g, cond=self.cond,
                                                                          with_outside=True)
                if lp_t_old is None:
                    lp_t_old, lp_a_old = lp_t.detach(), lp_a.detach()
                if lp_a_ref is None:
                    lp_a_ref = lp_a.detach()
                loss, st = rl_loss(lp_t, lp_t_old, lp_a, lp_a_old, lp_a_ref, adv, tm, am,
                                   beta_audio=self.beta_audio, text_only=self.text_only, n_audio_total=n_audio_total)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at update {self.update}")
                loss.backward()
            finally:
                policy.set_checkpointing(self.lm, False)
            t_bwd += time.time() - t0
            with torch.no_grad():
                ent = entropy_topk(tl.detach(), g.get("temp_text", 0.8), g.get("top_k_text", 250))
                agg["ent_sum"] += float((ent * tm).sum())
                agg["pad"] += float((((text == 0) | (text == 3)) & tm).sum())
                dev_t = ((lp_t - lp_t_old).abs() * tm).max().item()
                agg["ratio_dev_max"] = max(agg["ratio_dev_max"], dev_t)
                agg["outside_t"] += int((out_t & tm).sum())
                agg["outside_a"] += int((out_a & am).sum())
            for k in ("n_text", "n_audio", "kl_sum", "clip_t", "clip_a", "ratio_t_sum", "ratio_a_sum", "pg"):
                agg[k] += float(st.get(k, 0.0))
            del lp_t, lp_a, tl, loss
        t0 = time.time()
        gn = torch.nn.utils.clip_grad_norm_(self.params, 1.0).item()
        lr = self._lr()
        for pg_ in self.opt.param_groups:
            pg_["lr"] = lr
        self.opt.step()
        t_bwd += time.time() - t0
        nt, na = max(1.0, agg["n_text"]), max(1.0, agg["n_audio"])
        met = [r["reward"]["metrics"] for r in rollouts]

        def mean(k):
            v = [x[k] for x in met if x.get(k) is not None]
            return float(np.mean(v)) if v else None
        m.update(
            reward={t: float(np.mean([v for r in rollouts for _, v in r["reward"]["terms"][t] if v is not None] or [0.0]))
                    for t in ("R1", "R2", "R3", "R4", "R5", "pre")},
            guards=float(np.mean([r["reward"]["guards"] for r in rollouts])),
            policy=dict(kl_audio=agg["kl_sum"] / na if not self.text_only else 0.0, entropy_text=agg["ent_sum"] / nt,
                        clip_frac=(agg["clip_t"] + agg["clip_a"]) / (nt + (0 if self.text_only else na)),
                        ratio_mean=(agg["ratio_t_sum"] + agg["ratio_a_sum"]) / (nt + (0 if self.text_only else na)),
                        ratio_logdev_max=agg["ratio_dev_max"], grad_norm=gn, lr=lr, pg=agg["pg"],
                        topk_outside_text=agg["outside_t"], topk_outside_audio=agg["outside_a"]),
            rollout=dict(first_word_s=mean("first_word_s"), end_offset_s=mean("end_offset_s"), lag_s=mean("lag_s"),
                         pad_frac=agg["pad"] / nt, len_ratio=mean("len_ratio"), long_pauses=mean("long_pauses"),
                         chrf_pp=mean("chrf_pp"), gate_frac=float(np.mean([x["gated"] for x in met])),
                         steps_mean=float(np.mean(S_all)), noise_groups=sum(1 for gg in kept_groups if gg[0]["noise"])),
            perf=dict(gen_s=t_gen, oldlp_s=t_old, reflp_s=t_ref, bwd_s=t_bwd, reward_s=t_rew),
        )
        return m, prompts

    # ------------------------------------------------------------------ abort rules (SPEC 10)
    def check_abort(self, m: dict, passes: int = 1) -> str | None:
        p, r = m.get("policy"), m.get("rollout")
        if not p:
            return None
        if not self.ref_stats:
            self.ref_stats = dict(entropy_text=p["entropy_text"], pad_frac=r["pad_frac"])
            return None
        why = []
        if p["kl_audio"] > 0.1:
            why.append(f"audio KL {p['kl_audio']:.3f} > 0.1")
        if p["entropy_text"] < 0.7 * self.ref_stats["entropy_text"]:
            why.append(f"text entropy {p['entropy_text']:.3f} < 70% of {self.ref_stats['entropy_text']:.3f}")
        if abs(r["pad_frac"] - self.ref_stats["pad_frac"]) > 0.15:
            why.append(f"pad share {r['pad_frac']:.3f} vs {self.ref_stats['pad_frac']:.3f}")
        if passes > 1 and p["clip_frac"] > 0.3:
            why.append(f"clip fraction {p['clip_frac']:.3f} > 0.3")
        return "; ".join(why) or None


def _append_jsonl(path: Path, row: dict) -> None:
    from .safety import prepare_write
    p = prepare_write(path) if not Path(path).exists() else Path(path)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


_UTMOS = None


def run_dev(tr: Trainer, a) -> str | None:
    """Val-suite dev eval with the current adapter (same process, same model); -> dev abort reason or None."""
    global _UTMOS
    from . import dev_eval
    if _UTMOS is None:
        try:
            _UTMOS = dev_eval.Utmos()
        except Exception as exc:  # noqa: BLE001
            log(f"UTMOS unavailable ({exc}); dev eval without it")
            _UTMOS = False
    name = f"{a.run}_u{tr.update:05d}"
    summ, rows = dev_eval.evaluate(tr.info, tr.lm, tr.mimi, tr.tok, tr.gen_config, tr.generator.B,
                                   utmos=_UTMOS or None, wav_dir=scratch() / "dev" / name)
    ref = dev_eval.reference(a.dev_ref)
    why = dev_eval.dev_abort(summ, ref) if ref else None
    summ.update(name=name, run=a.run, update=tr.update, ckpt=f"ckpt_{tr.update:05d}", scale=1.0,
                temp_text=tr.gen_config.get("temp_text"), dev_abort=why, ref=a.dev_ref)
    from .common import write_jsonl
    write_jsonl(scratch() / "dev" / name / "per_clip.jsonl", rows)
    dev_eval.append_dev(summ)
    log(f"[{a.run}] DEV u{tr.update}: chrF {summ['chrf']:.2f} l3 {summ['l3_s']} end {summ['end_offset_s']} "
        f"audio_end {summ['audio_end_offset_s']} utmos {summ['utmos']} flips {summ['flip_rate']} abort={why}")
    return why


def last_good_dev(tr: Trainer, a) -> Path | None:
    from . import dev_eval
    p = ROOT / "logs" / "rl_dev.jsonl"
    if not p.is_file():
        return None
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    good = [r for r in rows if r.get("run") == a.run and not r.get("dev_abort") and r.get("update", 0) < tr.update]
    for r in reversed(good):
        d = tr.run_dir / r["ckpt"]
        if (d / "state.pt").is_file():
            return d
    return None


def build_trainer(a) -> Trainer:
    dec = load_decisions()
    G = int(a.G or dec.get("G", 4))
    clips = int(a.clips or (7 if G == 6 else 10))
    weights = dec.get("weights") or {}
    ovr = {}
    if dec.get("temp_text") is not None and not os.environ.get("RL_TEMP_TEXT"):
        ovr["temp_text"] = float(dec["temp_text"])
    return Trainer(a.model_dir, Path(a.run_dir), lr=a.lr, seed=a.seed, G=G, clips_per_update=clips,
                   micro=a.micro, beta_audio=a.beta_audio, text_only=a.text_only, weights=weights,
                   beta_r1=int(dec.get("beta_r1", 1)), q_thres=dec.get("q_thres"), gen_overrides=ovr,
                   old_pass=a.old_pass)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model-dir", default=str(scratch() / "models" / "v9_best"))
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--updates", type=int, required=True, help="stop after this update index (absolute)")
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "20261204")))
    ap.add_argument("--G", type=int, default=0)
    ap.add_argument("--clips", type=int, default=0)
    ap.add_argument("--micro", type=int, default=int(os.environ.get("RL_MICRO", "4")))
    ap.add_argument("--beta-audio", type=float, default=_env_float("RL_BETA_AUDIO", 0.02))
    ap.add_argument("--text-only", action="store_true", default=os.environ.get("RL_TEXT_ONLY", "0") == "1")
    ap.add_argument("--old-pass", action="store_true")
    ap.add_argument("--deadline", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-from", default=None, help="start from this checkpoint dir (adapter + optimiser)")
    ap.add_argument("--ckpt-every", type=int, default=CKPT_EVERY)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--dev-every", type=int, default=0, help="in-process dev eval (val suite) every N updates")
    ap.add_argument("--dev-ref", default="v9_best", help="rl_dev.jsonl name of the reference for dev aborts")
    a = ap.parse_args(argv)
    a.run_dir = a.run_dir or str(scratch() / "runs" / a.run)
    deadline = parse_deadline(a.deadline)
    tr = build_trainer(a)
    if a.resume and tr.latest_ckpt():
        tr.load(tr.latest_ckpt())
        log(f"resumed {a.run} at update {tr.update} from {tr.latest_ckpt().name}")
    elif a.init_from:
        tr.load(Path(a.init_from))
        log(f"{a.run}: initialised from {a.init_from} (update {tr.update})")
    log_path = ROOT / "logs" / f"rl_train_{a.run}.jsonl"
    manifest = tr.run_dir / "prompt_manifest.jsonl"
    write_json(tr.run_dir / "config.json", dict(
        run=a.run, model_dir=a.model_dir, lr=a.lr, seed=a.seed, G=tr.G, clips=tr.n_clips, micro=a.micro,
        beta_audio=a.beta_audio, text_only=a.text_only, gen_config=tr.gen_config, weights=tr.weights,
        beta_r1=tr.beta_r1, q_thres=tr.q_thres, lora=dict(rank=16, alpha=32, modules=len(tr.lora_names)),
        old_pass=a.old_pass, deadline=a.deadline))
    status, per_update = "done", []
    while tr.update < a.updates:
        if per_update and seconds_left(deadline) < 1.5 * float(np.median(per_update[-5:])) + 120:
            status = "deadline"
            break
        t0 = time.time()
        try:
            m, prompts = tr.step()
        except Exception:
            tr.save(f"crash_{tr.update:05d}")
            raise
        m["wall_s"] = time.time() - t0
        per_update.append(m["wall_s"])
        why = tr.check_abort(m)
        m["abort"] = why
        _append_jsonl(log_path, m)
        for p in prompts:
            _append_jsonl(manifest, p)
        p_, r_ = m.get("policy") or {}, m.get("rollout") or {}
        log(f"[{a.run}] update {tr.update} kept {m['groups_kept']}/{m['groups_drawn']} "
            f"R4 {m.get('reward', {}).get('R4', float('nan')):.3f} end {r_.get('end_offset_s')} "
            f"kl {p_.get('kl_audio', 0):.4f} H {p_.get('entropy_text', 0):.3f} gn {p_.get('grad_norm', 0):.3f} "
            f"{m['wall_s']:.0f}s")
        tr.update += 1
        if why:
            tr.trips += 1
            last = tr.latest_ckpt()
            log(f"ABORT RULE TRIPPED ({tr.trips}): {why}")
            if tr.trips >= 2 or last is None:
                status = "stopped_abort"
                tr.save(f"aborted_{tr.update:05d}")
                break
            trips = tr.trips
            tr.load(last)
            tr.trips, tr.lr_factor = trips, tr.lr_factor * 0.5
            log(f"rolled back to {last.name}, LR factor {tr.lr_factor}")
            continue
        if tr.update % a.ckpt_every == 0 or (a.dev_every and tr.update % a.dev_every == 0):
            tr.save()
        if a.dev_every and tr.update % a.dev_every == 0:
            dwhy = run_dev(tr, a)
            if dwhy:
                tr.trips += 1
                log(f"DEV ABORT RULE TRIPPED ({tr.trips}): {dwhy}")
                good = last_good_dev(tr, a)
                if tr.trips >= 2 or good is None:
                    status = "stopped_abort"
                    break
                trips = tr.trips
                tr.load(good)
                tr.trips, tr.lr_factor = trips, tr.lr_factor * 0.5
                tr.save()
                log(f"rolled back to {good.name} (last dev-good), LR factor {tr.lr_factor}")
    if status != "stopped_abort":
        tr.save()
    out = dict(run=a.run, status=status, update=tr.update, trips=tr.trips, lr_factor=tr.lr_factor,
               median_update_s=float(np.median(per_update)) if per_update else None, log=str(log_path))
    write_json(Path(a.out_json) if a.out_json else tr.run_dir / "train_result.json", out)
    log(json.dumps(out))
    return 0 if status in ("done", "deadline") else 3


if __name__ == "__main__":
    sys.exit(main())
