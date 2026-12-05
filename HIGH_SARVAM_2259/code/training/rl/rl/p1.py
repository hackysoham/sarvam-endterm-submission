"""P1 merge / code-path reproduction (SPEC section 7).

P1a greedy, 20 val-suite clips: RecordingGenerator == fast_suite.BatchModel on the v2_best folder
    (identical text pieces, frames, stop reasons and step counts).
P1b deployment sampling (audio temp RL_AUDIO_TEMP, text temp as configured), 50 clips, same seed:
    identical outputs again (same RNG use), and chrF++ / first-word / end-offset vs the v2_best
    eval run on the same clips when its fast_suite file is found (paired 95% CI must include 0).
P1c recording consistency: the text token recorded at sampling step k - TEXT_LAG decodes to the piece
    fast_suite stamps at loop k (checks the delay bookkeeping on the real model).

  python -m rl.p1 MODEL_DIR OUT_JSON
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import numpy as np

from .common import ROOT, add_vendor_path, log, read_jsonl, write_json
from .gen import RecordingGenerator, text_lag


def gen_overrides(lm_gen_config: dict) -> dict:
    o = {}
    if os.environ.get("RL_AUDIO_TEMP"):
        o["temp"] = float(os.environ["RL_AUDIO_TEMP"])
    if os.environ.get("RL_TEMP_TEXT"):
        o["temp_text"] = float(os.environ["RL_TEMP_TEXT"])
    for k, env in (("top_k", "RL_TOP_K"), ("top_k_text", "RL_TOP_K_TEXT")):
        if os.environ.get(env):
            o[k] = int(os.environ[env])
    return o


def _same(a, b) -> tuple[bool, str]:
    keys = ("texts", "stop", "steps", "n_frames")
    for k in keys:
        x, y = a[k], b[k]
        if k == "texts":
            x, y = [tuple(t) for t in x], [tuple(t) for t in y]
        if x != y:
            return False, f"{k} differs: {str(x)[:120]} vs {str(y)[:120]}"
    return True, ""


def _consistency(row, tok, lag) -> tuple[int, int]:
    ok = bad = 0
    for k, piece in row["texts"]:
        s = k - lag
        if 0 <= s < len(row["text"]):
            p = tok.id_to_piece(int(row["text"][s])).replace("▁", " ")
            ok += p == piece
            bad += p != piece
    return ok, bad


def main(model_dir: str, out_json: str) -> int:
    add_vendor_path()
    import fast_suite as fs  # noqa: E402
    import torch
    suite = [c for c in read_jsonl(ROOT / "data/suite_v1.jsonl") if c["kind"] == "speech"]
    rng = random.Random(20261204)
    sample = rng.sample(suite, min(50, len(suite)))
    greedy_clips, samp_clips = sample[:20], sample
    wav = {c["cid"]: fs.load_audio(c) for c in sample}
    res = dict(model_dir=model_dir)
    lm_cfg = json.loads((Path(model_dir) / "config.json").read_text()).get("lm_gen_config", {})
    over = gen_overrides(lm_cfg)
    res["lm_gen_config_folder"], res["overrides"] = lm_cfg, over
    ok_all = True

    # P1a: greedy identity (batch 20)
    B = len(greedy_clips)
    ref = fs.BatchModel(model_dir, B, None, greedy=True)
    r_ref = ref.run([wav[c["cid"]] for c in greedy_clips], seed=1234)
    del ref
    torch.cuda.empty_cache()
    mine = RecordingGenerator.from_folder(model_dir, B, greedy=True)
    r_me = mine.run([wav[c["cid"]] for c in greedy_clips], seed=1234)
    lag = text_lag(mine.delays)
    diffs = [(c["cid"], why) for c, a, b in zip(greedy_clips, r_ref, r_me) for same, why in [_same(a, b)] if not same]
    cons = [_consistency(r, mine.tok, lag) for r in r_me]
    res["p1a_greedy"] = dict(n=B, mismatches=diffs[:10], n_mismatch=len(diffs))
    res["p1c_consistency"] = dict(ok=sum(c[0] for c in cons), bad=sum(c[1] for c in cons), text_lag=lag,
                                  delays=list(mine.delays))
    ok_all &= not diffs and res["p1c_consistency"]["bad"] == 0
    del mine
    torch.cuda.empty_cache()

    # P1b: deployment sampling identity (2 batches of 25) + metrics vs the v2_best eval run
    B = 25
    ref = fs.BatchModel(model_dir, B, over.get("temp_text"))
    for k in ("temp", "top_k", "top_k_text"):
        if k in over:
            setattr(ref.gen, k, over[k])
    rows_ref = []
    for b in range(0, len(samp_clips), B):
        rows_ref += ref.run([wav[c["cid"]] for c in samp_clips[b:b + B]], seed=4321 + b)
    del ref
    torch.cuda.empty_cache()
    mine = RecordingGenerator.from_folder(model_dir, B, gen_overrides=over)
    rows_me = []
    for b in range(0, len(samp_clips), B):
        rows_me += mine.run([wav[c["cid"]] for c in samp_clips[b:b + B]], seed=4321 + b)
    diffs = [(c["cid"], why) for c, a, b in zip(samp_clips, rows_ref, rows_me) for same, why in [_same(a, b)] if not same]
    res["p1b_sampling"] = dict(n=len(samp_clips), gen_config=mine.gen_config, n_mismatch=len(diffs), mismatches=diffs[:10])
    ok_all &= not diffs

    import sacrebleu
    per = {c["cid"]: fs.clip_metrics(r, c) for c, r in zip(samp_clips, rows_me)}
    for c in samp_clips:
        per[c["cid"]]["chrf"] = sacrebleu.sentence_chrf(fs.norm(per[c["cid"]]["hyp"]), [fs.norm(c["ref"])], word_order=2).score
    mean = lambda k: float(np.mean([p[k] for p in per.values() if p.get(k) is not None]))  # noqa: E731
    res["p1b_metrics"] = {k: mean(k) for k in ("chrf", "first_word_s", "end_offset_s", "laal_s")}
    ref_file = os.environ.get("V9_BEST_SUITE_RUN") or ""
    if not ref_file:
        disc = json.loads((ROOT / "configs/discovered.json").read_text()) if (ROOT / "configs/discovered.json").exists() else {}
        cands = [f for f in disc.get("fast_suite_files", []) if "dep04" in f and f.endswith(".jsonl") and "ta06" in f]
        ref_file = cands[0] if len(cands) == 1 else ""
    if ref_file and Path(ref_file).is_file():
        rows = {json.loads(l)["cid"]: json.loads(l) for l in open(ref_file, encoding="utf-8")}
        ids = [c["cid"] for c in samp_clips if c["cid"] in rows]
        cmp = {}
        for k in ("chrf", "first_word_s", "end_offset_s"):
            a, b = [], []
            for c in samp_clips:
                if c["cid"] not in rows:
                    continue
                m = fs.clip_metrics(rows[c["cid"]], c)
                if k == "chrf":
                    m["chrf"] = sacrebleu.sentence_chrf(fs.norm(m["hyp"]), [fs.norm(c["ref"])], word_order=2).score
                if m.get(k) is not None and per[c["cid"]].get(k) is not None:
                    a.append(m[k]); b.append(per[c["cid"]][k])
            if a:
                d, lo, hi = fs.paired_ci(a, b)
                cmp[k] = dict(n=len(a), mean_diff=d, ci_lo=lo, ci_hi=hi, within_noise=lo <= 0 <= hi)
        res["p1b_vs_v9best_eval"] = dict(file=ref_file, n=len(ids), cmp=cmp)
        res["p1b_within_noise"] = all(v["within_noise"] for v in cmp.values()) if cmp else None
    else:
        res["p1b_vs_v9best_eval"] = "no v2xdep040ta060 fast_suite file found (set V9_BEST_SUITE_RUN in configs/rl.env)"
        res["p1b_within_noise"] = None
    res["pass"] = bool(ok_all)
    write_json(out_json, res)
    print(json.dumps({k: res[k] for k in ("p1a_greedy", "p1c_consistency", "p1b_metrics", "p1b_within_noise", "pass")
                      if k in res}, indent=1, default=str), flush=True)
    log("P1 " + ("PASS" if ok_all else "FAIL"))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
