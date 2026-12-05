"""Dev eval on the frozen fast_suite val suite (SPEC 9, 11; safety item 4). Val only, never test.

200 speech clips + 40 noise-only clips, generated exactly like fast_suite gen (speech sorted by duration,
then noise; batches of B; seed 1234 + batch offset; deployment sampling), scored on the model's own text
stream and decoded-audio energy (no ASR):

  chrf (corpus chrF++ vs the suite reference), flip_rate / neg_count_err (Hindi-side negation counts),
  entity_recall, first_word_s / end_offset_s / laal_s / long_pauses_per_min (= fast_suite.clip_metrics),
  l3_s (L3-style lag: mean lateness of hypothesis words vs the en_text token deadlines), len_ratio,
  pause_guard, noise_only_with_words, utmos (utmos22_strong, long pauses trimmed, = fast_suite / run_eval A1),
  audio_first_s / audio_end_offset_s (timing.audio_offsets, from per-frame RMS) next to the text timings.

In-process (trainer, every 50 updates): evaluate(tr.info, tr.lm, tr.mimi, tr.tok, cfg, B) with the current
adapter. CLI (checkpoints, selection):
    python -m rl.dev_eval --adapter RUN/ckpt_00050/adapter.safetensors [--scale 0.75] [--temp-text 0.9]
                          --name NAME [--n-speech 100] [--no-utmos]
Writes logs/rl_dev.jsonl (one summary row per eval) and $RL_SCRATCH/dev/<name>/{per_clip.jsonl, *.wav (4)}.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from .common import ROOT, SR, add_vendor_path, log, read_jsonl, scratch, write_json, write_jsonl

SEED_BASE = 1234
N_WAVS = 4


def suite():
    s = read_jsonl(ROOT / "data" / "suite_v1.jsonl")
    prepped = {c["cid"]: c for c in read_jsonl(ROOT / "data" / "suite_clips.jsonl")}
    return s, prepped


def _l3_lag(words, deadlines) -> float | None:
    if not words or not deadlines:
        return None
    n_h, n_r = len(words), len(deadlines)
    lat = [max(0.0, t - deadlines[min(n_r - 1, (i * n_r) // n_h)]) for i, (_, t) in enumerate(words)]
    return float(np.mean(lat))


class Utmos:
    """utmos22_strong from the team's existing torch hub cache (read-only); no download, no write."""

    def __init__(self, device="cuda"):
        import torch
        home = Path(os.path.expanduser("~/.cache/torch/hub"))
        repo = home / "tarepan_SpeechMOS_v1.2.0"
        if not repo.is_dir():
            raise FileNotFoundError(f"{repo} missing (UTMOS cache)")
        old = torch.hub.get_dir()
        torch.hub.set_dir(str(home))
        try:
            self.model = torch.hub.load(str(repo), "utmos22_strong", source="local", trust_repo=True).to(device).eval()
        finally:
            torch.hub.set_dir(old)
        self.device = device

    def __call__(self, wav24: np.ndarray) -> float | None:
        import soxr
        import torch
        add_vendor_path()
        import fast_suite
        w16 = soxr.resample(wav24, SR, 16000).astype(np.float32)
        t = fast_suite.trim_long_pauses(w16)
        if t is None:
            return None
        with torch.inference_mode():
            return float(self.model(torch.from_numpy(t).unsqueeze(0).to(self.device), 16000).item())


def evaluate(info, lm, mimi, tok, gen_config: dict, B: int, *, n_speech: int | None = None, utmos=None,
             wav_dir: Path | None = None) -> tuple[dict, list[dict]]:
    import sacrebleu
    from .gen import RecordingGenerator, words_with_times
    from .rewards import score_rollout
    from .textnorm import english_negations, norm_words
    from .timing import audio_offsets
    add_vendor_path()
    import fast_suite
    clips, prepped = suite()
    speech = sorted([c for c in clips if c["kind"] == "speech"], key=lambda c: c["duration"])
    if n_speech:
        speech = speech[:: max(1, len(speech) // n_speech)][:n_speech]
    noise = [c for c in clips if c["kind"] == "noise_only"] if not n_speech else []
    todo = speech + noise
    gen = RecordingGenerator(info, lm, mimi, tok, B, gen_config, persistent=False)
    rows, utm = [], []
    t0 = time.time()
    for b in range(0, len(todo), B):
        grp = todo[b:b + B]
        res = gen.run([fast_suite.load_audio(c) for c in grp], seed=SEED_BASE + b, keep_audio=True)
        for c, r in zip(grp, res):
            wav = r.pop("_audio", np.zeros(0, np.float32))
            row = dict(cid=c["cid"], kind=c["kind"], stratum=c["stratum"], stop=r["stop"], steps=r["steps"])
            fm = fast_suite.clip_metrics(dict(texts=r["texts"], rms=r["rms"], n_frames=r["n_frames"]), c)
            row.update({k: fm.get(k) for k in ("hyp", "n_words", "first_word_s", "end_offset_s", "laal_s",
                                               "pauses_per_min", "long_pauses")})
            row.update(audio_offsets(r["rms"], r["n_frames"]))
            if c["kind"] == "speech":
                words = words_with_times(r["texts"])
                p = prepped.get(c["cid"])
                if p is not None:
                    sc = score_rollout(p, words)
                    n_hi = int(p["n_neg"])
                    n_en = english_negations(norm_words(row["hyp"]))
                    row.update(neg_err=abs(n_en - n_hi), flip=int((n_hi > 0) != (n_en > 0)),
                               ent_recall=sc["metrics"]["ent_recall"], len_ratio=sc["metrics"]["len_ratio"],
                               pause_guard=sc["metrics"]["guard_why"].get("pause", 0),
                               l3_s=_l3_lag(words, p["deadlines"]))
                if utmos is not None and len(wav):
                    row["utmos"] = utmos(wav)
                if wav_dir is not None and len([x for x in rows if x.get("_wav")]) < N_WAVS and len(wav):
                    import soundfile as sf
                    from .safety import prepare_write
                    sf.write(str(prepare_write(Path(wav_dir) / f"{c['cid']}.wav")), wav, SR, subtype="PCM_16")
                    row["_wav"] = True
            rows.append(row)
        log(f"  dev batch {b // B + 1}/{math.ceil(len(todo) / B)} ({time.time() - t0:.0f}s)")
    sp = [r for r in rows if r["kind"] == "speech"]
    refs = {c["cid"]: c["ref"] for c in speech}

    def mean(k, rs=sp):
        v = [r[k] for r in rs if r.get(k) is not None and not (isinstance(r[k], float) and math.isnan(r[k]))]
        return float(np.mean(v)) if v else None
    hyps = [fast_suite.norm(r["hyp"]) for r in sp]
    chrf = sacrebleu.corpus_chrf(hyps, [[fast_suite.norm(refs[r["cid"]]) for r in sp]], word_order=2).score
    summ = dict(n_speech=len(sp), n_noise=len(rows) - len(sp), chrf=chrf, flip_rate=mean("flip"),
                neg_count_err=mean("neg_err"), entity_recall=mean("ent_recall"), first_word_s=mean("first_word_s"),
                end_offset_s=mean("end_offset_s"), l3_s=mean("l3_s"), laal_s=mean("laal_s"),
                long_pauses_per_min=mean("pauses_per_min"), len_ratio=mean("len_ratio"), pause_guard=mean("pause_guard"),
                noise_only_with_words=sum(1 for r in rows if r["kind"] == "noise_only" and r["n_words"]),
                utmos=mean("utmos"), audio_first_s=mean("audio_first_s"), audio_end_offset_s=mean("audio_end_offset_s"),
                empty_rate=sum(1 for r in sp if not r["n_words"]) / max(1, len(sp)),
                gen_config=gen_config, seconds=time.time() - t0)
    for r in rows:
        r.pop("_wav", None)
    return summ, rows


DEV_ABORT = dict(utmos=-0.10, chrf=-1.0, flip_rate=+0.03, entity_recall=-0.02, long_pauses_per_min=+0.5)


def dev_abort(cur: dict, ref: dict) -> str | None:
    """SPEC 10 dev rules vs v2_best on the same suite."""
    why = []
    for k, lim in DEV_ABORT.items():
        if cur.get(k) is None or ref.get(k) is None:
            continue
        d = cur[k] - ref[k]
        if (lim < 0 and d < lim) or (lim > 0 and d > lim):
            why.append(f"{k} {d:+.3f} (limit {lim:+})")
    if cur.get("len_ratio") is not None and cur["len_ratio"] < 0.92:
        why.append(f"len_ratio {cur['len_ratio']:.3f} < 0.92")
    if cur.get("noise_only_with_words") is not None and ref.get("noise_only_with_words") is not None \
            and cur["n_noise"] and cur["noise_only_with_words"] - ref["noise_only_with_words"] >= 3:
        why.append(f"noise-only clips with words {cur['noise_only_with_words']} vs {ref['noise_only_with_words']}")
    return "; ".join(why) or None


def append_dev(row: dict) -> None:
    from .safety import prepare_write
    p = ROOT / "logs" / "rl_dev.jsonl"
    if not p.exists():
        prepare_write(p)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n")


def reference(name: str = "v2_best") -> dict | None:
    p = ROOT / "logs" / "rl_dev.jsonl"
    if not p.is_file():
        return None
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [r for r in rows if r.get("name") == name]
    return rows[-1] if rows else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model-dir", default=str(scratch() / "models" / "v2_best"))
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--temp-text", type=float, default=None)
    ap.add_argument("--n-speech", type=int, default=None)
    ap.add_argument("--batch", type=int, default=40)
    ap.add_argument("--no-utmos", action="store_true")
    ap.add_argument("--no-probe-temp", action="store_true", help="v2_best reference: deployment temp_text")
    ap.add_argument("--run", default=None)
    ap.add_argument("--update", type=int, default=None)
    ap.add_argument("--ref", default=None, help="rl_dev.jsonl name to check the dev abort rules against")
    a = ap.parse_args(argv)
    from . import policy
    from .gen import load_model_folder
    from .p1 import gen_overrides
    info, lm, mimi, tok = load_model_folder(a.model_dir)
    lm.eval()
    policy.attach(lm)
    if a.adapter:
        policy.load(lm, a.adapter)
        policy.set_scale(lm, a.scale)
    cfg = dict(info.lm_gen_config)
    cfg.update(gen_overrides(cfg))
    dec = json.loads((ROOT / "configs" / "probe_decisions.json").read_text()) if (ROOT / "configs" / "probe_decisions.json").is_file() else {}
    if dec.get("temp_text") is not None and not os.environ.get("RL_TEMP_TEXT") and not a.no_probe_temp:
        cfg["temp_text"] = float(dec["temp_text"])
    if a.temp_text is not None:
        cfg["temp_text"] = a.temp_text
    ut = None if a.no_utmos else Utmos()
    out_dir = scratch() / "dev" / a.name
    summ, rows = evaluate(info, lm, mimi, tok, cfg, a.batch, n_speech=a.n_speech, utmos=ut, wav_dir=out_dir)
    summ.update(name=a.name, adapter=a.adapter, scale=a.scale, temp_text=cfg.get("temp_text"), run=a.run,
                update=a.update, ckpt=Path(a.adapter).parent.name if a.adapter else None, ref=a.ref)
    if a.ref:
        ref = reference(a.ref)
        summ["dev_abort"] = dev_abort(summ, ref) if ref else None
    write_jsonl(out_dir / "per_clip.jsonl", rows)
    write_json(out_dir / "summary.json", summ)
    append_dev(summ)
    log("DEV " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summ.items() if k != "gen_config"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
