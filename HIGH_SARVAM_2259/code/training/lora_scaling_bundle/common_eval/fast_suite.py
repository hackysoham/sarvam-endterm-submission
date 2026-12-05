"""Fast, key-free validation suite for comparing v8 variants (items 1, 4, 5, 18).

VALIDATION split only (never test): 200 speech clips, seeded and stratified toward where v7
lost (real long, real numbers, synthetic long), plus 40 noise-only clips (filler check).

Generation is BATCHED (B streams in one LMGen, official server loop per stream: 80 ms
frames, input EOS after the real end, stop on model EOS / 3 s output silence / 30 s tail).
Timing comes only from step indices (word time = step x 0.08 + 0.0248 s, the calibrated
timeline), so GPU load cannot change any number: the timing guard is structural. Scores use
the model's own text stream (no ASR) and decoded output energy (pauses).

  gen:   python fast_suite.py gen MODEL_DIR OUT.jsonl [--temp-text 0.6] [--batch 16]
  score: python fast_suite.py score A.jsonl B.jsonl ... [--metricx]   (A = reference)

External dependencies (set via env vars):
  SARVAM_V7_ROOT: path to sarvam_v7 directory (contains lora_finetuning/ and sarvam_v7_data/)
  FAST_SUITE_SSD: path to local SSD for cache/suite files (default: /mnt/localssd/$USER)
  FAST_SUITE_FILE: alternative clip list (default: $FAST_SUITE_SSD/fast_suite/suite_v1.jsonl)
  Or individually:
  SARVAM_LORA_FINETUNING: path to sarvam_v7/lora_finetuning (for .env.run)
  SARVAM_V7_DATA: path to sarvam_v7_data (for val.jsonl, val_pairs.staged.jsonl)
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import statistics as st
from pathlib import Path

import numpy as np

SR, FRAME, FRAME_S, OFFSET_S = 24000, 1920, 0.08, 0.0248
MAX_TAIL_S, TAIL_STOP_SILENCE_S, SPEECH_RMS = 30.0, 3.0, 1e-3
VAD_RMS, LONG_PAUSE_S = 0.01, 1.0
N_NOISE_ONLY, NOISE_ONLY_S = 40, 10.0
QUOTAS = [("real_long", 30), ("real_numbers", 30), ("real_other", 80), ("syn_long", 25), ("syn_other", 35)]
USER = os.environ.get("USER", "unknown")

# Configurable paths via environment variables
SARVAM_V7_ROOT = os.environ.get("SARVAM_V7_ROOT")
FAST_SUITE_SSD = Path(os.environ.get("FAST_SUITE_SSD", f"/mnt/localssd/{USER}"))

if SARVAM_V7_ROOT:
    SARVAM_V7_ROOT = Path(SARVAM_V7_ROOT)
    SARVAM_LORA_FINETUNING = SARVAM_V7_ROOT / "lora_finetuning"
    DATA_ROOT = SARVAM_V7_ROOT / "sarvam_v7_data"
else:
    SARVAM_LORA_FINETUNING = Path(os.environ.get("SARVAM_LORA_FINETUNING", Path.home() / "sarvam_v7" / "lora_finetuning"))
    DATA_ROOT = Path(os.environ.get("SARVAM_V7_DATA", Path.home() / "sarvam_v7_data"))

# FAST_SUITE_FILE: an alternative clip list (e.g. held-out real noise for the noise patch); default unchanged
SUITE = Path(os.environ.get("FAST_SUITE_FILE") or FAST_SUITE_SSD / "fast_suite" / "suite_v1.jsonl")


def _env_run():
    env = {}
    env_path = SARVAM_LORA_FINETUNING / ".env.run"
    for line in open(env_path):
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.strip().split("=", 1)
            env[k] = v
    return env


def stratum(r):
    tags = r.get("challenge_tags") or {}
    if r["eval_stream"] == "real":
        return "real_long" if r["duration"] >= 20 else "real_numbers" if tags.get("is_challenge_numbers") else "real_other"
    return "syn_long" if r["duration"] >= 30 else "syn_other"


def build_suite():
    if SUITE.exists():
        return [json.loads(l) for l in open(SUITE, encoding="utf-8")]
    root = Path(_env_run()["PART_A_AUDIO_ROOT"])
    split = {json.loads(l)["id"]: json.loads(l) for l in open(DATA_ROOT / "splits/val.jsonl", encoding="utf-8")}
    pairs = [json.loads(l) for l in open(DATA_ROOT / "val_pairs.staged.jsonl", encoding="utf-8")]
    by = {}
    for p in sorted(pairs, key=lambda p: p["id"]):
        r = split.get(p["id"])
        if r is None or r["duration"] > 45:
            continue
        by.setdefault(stratum(r), []).append(dict(
            cid=p["id"], id=p["id"], kind="speech", stratum=stratum(r), stream=r["eval_stream"],
            duration=r["duration"], audio=str(root / p["part_a"]["audio"]),
            src=r["hindi"]["text"], ref=p["part_b"]["en_text"]))
    rng = random.Random(20261130)
    clips = []
    for name, n in QUOTAS:
        pool = by.get(name, [])
        clips += rng.sample(pool, min(n, len(pool)))
    kinds = ["brown", "pink", "white"]
    clips += [dict(cid=f"noise_{j:03d}", id=None, kind="noise_only", stratum="noise_only", stream="noise_only",
                   duration=NOISE_ONLY_S, noise=kinds[j % 3], seed=5000 + j, audio=None, src="", ref="")
              for j in range(N_NOISE_ONLY)]
    SUITE.parent.mkdir(parents=True, exist_ok=True)
    SUITE.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in clips), encoding="utf-8")
    return clips


def noise(kind, n, rng):
    w = rng.standard_normal(n).astype(np.float32)
    if kind == "white":
        return w
    f = np.fft.rfftfreq(n, 1 / SR)
    f[0] = f[1]
    x = np.fft.irfft(np.fft.rfft(w) / (f ** (1.0 if kind == "brown" else 0.5)), n).astype(np.float32)
    return x / (np.std(x) + 1e-9)


def load_audio(c):
    import soundfile as sf
    import soxr
    if c["kind"] == "noise_only" and not c.get("audio"):
        return (0.01 * noise(c["noise"], int(NOISE_ONLY_S * SR), np.random.default_rng(c["seed"]))).astype(np.float32)
    data, sr = sf.read(c["audio"], dtype="float32", always_2d=True)
    x = data.mean(axis=1)
    return soxr.resample(x, sr, SR, quality="HQ").astype(np.float32) if sr != SR else x


class BatchModel:
    def __init__(self, model_dir, batch, temp_text=None, greedy=False, temp_audio=None):
        import torch
        from moshi.models import LMGen, loaders
        from moshi.run_inference import get_condition_tensors
        d = Path(model_dir).resolve()
        cfg = json.loads((d / "config.json").read_text())
        loc = lambda k, dflt: (d / cfg.get(k, dflt)) if cfg.get(k, dflt) and (d / cfg.get(k, dflt)).exists() else cfg.get(k, dflt)
        info = loaders.CheckpointInfo.from_hf_repo("kyutai/hibiki-zero-3b-pytorch-bf16", loc("moshi_name", "model.safetensors"),
                                                   loc("mimi_name", None), loc("tokenizer_name", None), config_path=d / "config.json")
        self.torch, self.B = torch, batch
        self.mimi = info.get_mimi(device="cuda")
        self.tok = info.get_text_tokenizer()
        lm = info.get_moshi(device="cuda", dtype=torch.bfloat16, fuse_lora=True)
        cond = get_condition_tensors(info.model_type, lm, batch_size=batch, cfg_coef=1)
        self.gen_config = dict(info.lm_gen_config)
        if temp_text is not None:
            self.gen_config["temp_text"] = float(temp_text)
        if temp_audio is not None:
            self.gen_config["temp"] = float(temp_audio)
        if greedy:                      # deterministic check (batched vs single must match)
            self.gen_config["temp"] = 0.0
            self.gen_config["temp_text"] = 0.0
        self.gen = LMGen(lm, cfg_coef=1, condition_tensors=cond, **self.gen_config)
        self.eos = self.tok.eos_id()
        self.mimi.streaming_forever(batch)
        self.gen.streaming_forever(batch)

    def run(self, wavs, seed, keep_audio=False):
        torch, B = self.torch, self.B
        with torch.inference_mode():
            n = len(wavs)
            nf = [int(math.ceil(len(w) / FRAME)) for w in wavs] + [1] * (B - n)
            buf = np.zeros((B, max(nf) * FRAME), np.float32)
            for i, w in enumerate(wavs):
                buf[i, :len(w)] = w
            torch.manual_seed(seed)
            self.mimi.reset_streaming()
            self.gen.reset_streaming()
            texts = [[] for _ in range(B)]
            rms = [[] for _ in range(B)]
            audio = [[] for _ in range(B)]
            since_eos = [None] * B
            last_speech = [f - 1 for f in nf]
            stop = ["max_tail"] * B
            done = [i >= n for i in range(B)]
            steps = [0] * B
            skip, k = 1, 0
            max_k = max(nf) + int(MAX_TAIL_S / FRAME_S)
            while k < max_k and not all(done):
                frame = buf[:, k * FRAME:(k + 1) * FRAME] if (k + 1) * FRAME <= buf.shape[1] else np.zeros((B, FRAME), np.float32)
                codes = self.mimi.encode(torch.from_numpy(np.ascontiguousarray(frame)).cuda()[:, None, :])
                if skip:
                    self.mimi.reset_streaming()
                    skip -= 1
                rows = [i for i in range(B) if k == nf[i]]
                if rows:
                    codes[rows] = self.mimi.cardinality
                for c in range(codes.shape[-1]):
                    t = self.gen.step(codes[:, :, c:c + 1])
                    if t is None:
                        continue
                    pcm = self.mimi.decode(t[:, 1:]).float()
                    r = pcm.pow(2).mean(dim=tuple(range(1, pcm.dim()))).sqrt().cpu().numpy()
                    tids = t[:, 0, 0].cpu().tolist()
                    for i in range(B):
                        if done[i]:
                            continue
                        rms[i].append((k, round(float(r[i]), 5)))
                        if keep_audio:
                            audio[i].append(pcm[i].reshape(-1).cpu().numpy())
                        if r[i] > SPEECH_RMS:
                            last_speech[i] = max(last_speech[i], k)
                        if tids[i] == self.eos and since_eos[i] is None:
                            since_eos[i] = 0
                        elif tids[i] not in (0, 3):
                            texts[i].append((k, self.tok.id_to_piece(tids[i]).replace("▁", " ")))
                for i in range(B):
                    if done[i]:
                        continue
                    if since_eos[i] is not None:
                        since_eos[i] += 1
                    if k + 1 >= nf[i]:
                        if since_eos[i] is not None and since_eos[i] >= 3:
                            done[i], stop[i], steps[i] = True, "model_finished", k + 1
                        elif (k - last_speech[i]) * FRAME_S >= TAIL_STOP_SILENCE_S:
                            done[i], stop[i], steps[i] = True, "output_silent_after_input_end", k + 1
                k += 1
            for i in range(n):
                steps[i] = steps[i] or k
            out = [dict(texts=texts[i], rms=rms[i], stop=stop[i], steps=steps[i], n_frames=nf[i]) for i in range(n)]
            if keep_audio:
                for i in range(n):
                    out[i]["_audio"] = np.concatenate(audio[i]) if audio[i] else np.zeros(0, np.float32)
            return out


def cmd_gen(a):
    clips = build_suite()
    out = Path(a.out)
    done = {json.loads(l)["cid"] for l in open(out)} if out.exists() else set()
    todo = [c for c in clips if c["cid"] not in done]
    # long clips together: fewer wasted steps in a batch
    todo.sort(key=lambda c: (c["kind"] != "speech", c["duration"]))
    if a.limit:
        todo = todo[:a.limit]
    m = BatchModel(a.model_dir, a.batch, a.temp_text, a.greedy, a.temp_audio)
    meta = dict(model_dir=str(Path(a.model_dir).resolve()), temp_text=a.temp_text, temp_audio=a.temp_audio, gen_config=m.gen_config,
                seed_offset=a.seed_offset,
                batch=a.batch, suite=str(SUITE), suite_sha256=hashlib.sha256(SUITE.read_bytes()).hexdigest())
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, default=str))
    with open(out, "a", encoding="utf-8") as f:
        for b in range(0, len(todo), a.batch):
            group = todo[b:b + a.batch]
            res = m.run([load_audio(c) for c in group], seed=1234 + b + a.seed_offset, keep_audio=bool(a.save_audio))
            for c, r in zip(group, res):
                wav = r.pop("_audio", None)
                if wav is not None:
                    import soundfile as sf
                    Path(a.save_audio).mkdir(parents=True, exist_ok=True)
                    sf.write(str(Path(a.save_audio) / f"{c['cid']}.wav"), wav, SR, subtype="PCM_16")
                f.write(json.dumps(dict(cid=c["cid"], kind=c["kind"], stratum=c["stratum"], **r), ensure_ascii=False) + "\n")
            f.flush()
            print(f"batch {b // a.batch + 1}/{math.ceil(len(todo) / a.batch)} done", flush=True)
    print("FAST SUITE GEN DONE", a.out, flush=True)


def norm(s):
    s = re.sub(r"</?s>", " ", s or "").lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", s)).strip()


def words_with_times(texts):
    words = []
    for k, piece in texts:
        # [fix 2026-12-02] repeated end-of-speech markers (EOS after the first) were recorded as the piece
        # "</s>": glued to the last word (into MetricX/chrF input) or counted as a "word" on noise-only clips
        piece = piece.replace("</s>", "")
        if not piece.strip():
            continue
        t = k * FRAME_S + OFFSET_S
        if piece.startswith(" ") or not words:
            for j, w in enumerate(piece.split()):
                words.append([w, t])
        else:
            parts = piece.split()
            if parts:
                words[-1][0] += parts[0]
                words += [[w, t] for w in parts[1:]]
    return words


def clip_metrics(row, clip):
    words = words_with_times(row["texts"])
    hyp = " ".join(w for w, _ in words)
    src_s = row["n_frames"] * FRAME_S
    out = dict(hyp=hyp, n_words=len(words))
    if clip["kind"] == "noise_only":
        return out
    ref_n = max(1, len(norm(clip["ref"]).split()))
    if words:
        d = [t for _, t in words]
        tau = next((i + 1 for i, x in enumerate(d) if x >= src_s), len(d))
        rate = src_s / max(len(d), ref_n)
        out.update(first_word_s=d[0], end_offset_s=d[-1] - src_s,
                   laal_s=sum(d[i] - i * rate for i in range(tau)) / tau)
    sp = [k for k, r in row["rms"] if r > VAD_RMS]
    if len(sp) > 1:
        gaps = [b - a - 1 for a, b in zip(sp, sp[1:])]
        n_long = sum(g * FRAME_S > LONG_PAUSE_S for g in gaps)
        minutes = (sp[-1] - sp[0] + 1) * FRAME_S / 60
        out.update(long_pauses=n_long, pauses_per_min=n_long / minutes if minutes > 0 else None)
    return out


def metricx_scores(items):
    import torch
    from transformers import AutoTokenizer, MT5ForConditionalGeneration
    os.environ.setdefault("HF_HOME", str(FAST_SUITE_SSD / "eval_cache"))
    tok = AutoTokenizer.from_pretrained("google/mt5-xl")
    mx = MT5ForConditionalGeneration.from_pretrained("google/metricx-24-hybrid-xl-v2p6", torch_dtype=torch.bfloat16).cuda().eval()
    enc = [tok(f"source: {s} candidate: {h} reference: {r}", max_length=1536, truncation=True)["input_ids"][:-1] for s, h, r in items]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    scores = [None] * len(enc)
    for b in range(0, len(order), 8):
        ids = order[b:b + 8]
        batch = tok.pad({"input_ids": [enc[i] for i in ids]}, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            o = mx(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                   decoder_input_ids=torch.zeros((len(ids), 1), dtype=torch.long, device="cuda"))
        for i, s in zip(ids, o.logits[:, 0, 250089].float().cpu().tolist()):
            scores[i] = float(min(25.0, max(0.0, s)))
    del mx
    torch.cuda.empty_cache()
    return scores


def paired_ci(a, b, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(b, float) - np.asarray(a, float)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def cmd_score(a):
    import sacrebleu
    clips = {c["cid"]: c for c in build_suite()}
    runs = []
    for path in a.runs:
        rows = {json.loads(l)["cid"]: json.loads(l) for l in open(path, encoding="utf-8")}
        missing = [c for c in clips if c not in rows]
        if missing:
            raise SystemExit(f"{path}: {len(missing)} clips missing (generation not finished)")
        per = {cid: clip_metrics(rows[cid], clips[cid]) for cid in clips}
        runs.append((Path(path).stem, per))
    speech = [cid for cid in clips if clips[cid]["kind"] == "speech"]
    if a.metricx:
        for name, per in runs:
            cache = FAST_SUITE_SSD / "fast_suite" / f"{name}.metricx.json"
            if cache.exists():
                mxs = json.loads(cache.read_text())
            else:
                mxs = dict(zip(speech, metricx_scores([(clips[c]["src"], per[c]["hyp"], clips[c]["ref"]) for c in speech])))
                cache.write_text(json.dumps(mxs))
            for c in speech:
                per[c]["metricx"] = mxs[c]
    for name, per in runs:
        for c in speech:
            per[c]["chrf"] = sacrebleu.sentence_chrf(norm(per[c]["hyp"]), [norm(clips[c]["ref"])], word_order=2).score
    report = {}
    strata = ["all"] + sorted({clips[c]["stratum"] for c in speech})
    for name, per in runs:
        rep = {}
        for s in strata:
            ids = [c for c in speech if s == "all" or clips[c]["stratum"] == s]
            hyps, refs = [norm(per[c]["hyp"]) for c in ids], [norm(clips[c]["ref"]) for c in ids]
            r = dict(n=len(ids), chrf_corpus=sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score)
            for k in ("metricx", "laal_s", "first_word_s", "end_offset_s", "pauses_per_min"):
                v = [per[c][k] for c in ids if per[c].get(k) is not None]
                r[k] = st.mean(v) if v else None
            r["empty_rate"] = sum(per[c]["n_words"] == 0 for c in ids) / len(ids)
            rep[s] = r
        noise_ids = [c for c in clips if clips[c]["kind"] == "noise_only"]
        rep["noise_only"] = dict(clips_with_words=sum(per[c]["n_words"] > 0 for c in noise_ids),
                                 n=len(noise_ids), examples=[per[c]["hyp"][:60] for c in noise_ids if per[c]["n_words"]][:3])
        report[name] = rep
    ref_name, ref_per = runs[0]
    for name, per in runs[1:]:
        cmp = {}
        for k in ("chrf", "metricx", "laal_s", "first_word_s", "pauses_per_min"):
            ids = [c for c in speech if per[c].get(k) is not None and ref_per[c].get(k) is not None]
            if ids:
                cmp[k] = dict(zip(("mean_diff", "ci_lo", "ci_hi"), paired_ci([ref_per[c][k] for c in ids], [per[c][k] for c in ids])))
        report[name]["vs_" + ref_name] = cmp
    out = Path(a.out or (FAST_SUITE_SSD / "fast_suite" / ("score_" + "__".join(n for n, _ in runs) + ".json")))
    out.write_text(json.dumps(report, indent=2))
    cols = ("chrf_corpus", "metricx", "laal_s", "first_word_s", "end_offset_s", "pauses_per_min", "empty_rate")
    print(f"{'run':38s} " + " ".join(f"{c[:12]:>12s}" for c in cols) + "  noise-only w/ words")
    for name in report:
        r = report[name]["all"]
        print(f"{name[:38]:38s} " + " ".join(f"{(r[c] if r[c] is not None else float('nan')):12.3f}" for c in cols)
              + f"  {report[name]['noise_only']['clips_with_words']}/{report[name]['noise_only']['n']}")
    for name in report:
        if "vs_" + ref_name in report[name]:
            print(f"{name} vs {ref_name}: " + "; ".join(f"{k} {v['mean_diff']:+.3f} [{v['ci_lo']:+.3f},{v['ci_hi']:+.3f}]"
                                                      for k, v in report[name]["vs_" + ref_name].items()))
    print("strata:", {s: report[runs[0][0]][s]["n"] for s in strata})
    print("report:", out)


def trim_long_pauses(w16):
    """Same rule as run_eval A1: gaps > LONG_PAUSE_S shortened to 0.3 s (energy VAD, 80 ms frames)."""
    hop = 1280
    n = len(w16) // hop
    if n == 0:
        return None
    frames = w16[:n * hop].reshape(n, hop)
    speech = np.sqrt((frames ** 2).mean(axis=1)) > VAD_RMS
    idx = np.flatnonzero(speech)
    if len(idx) == 0:
        return None
    pieces, prev = [], None
    for k in idx:
        if prev is not None and k - prev - 1 > 0:
            gap = (k - prev - 1) * hop / 16000
            pieces.append(np.zeros(int(0.3 * 16000), np.float32) if gap > LONG_PAUSE_S
                          else frames[prev + 1:k].reshape(-1))
        pieces.append(frames[k])
        prev = k
    out = np.concatenate(pieces)
    return out if len(out) >= 8000 else None


def cmd_utmos(a):
    """A1 UTMOS (same model as run_eval: tarepan/SpeechMOS utmos22_strong, 16 kHz, long pauses trimmed)."""
    import soundfile as sf
    import soxr
    import torch
    model = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True, skip_validation=True).cuda().eval()
    scores = {}
    for d in a.dirs:
        sc = {}
        for f in sorted(Path(d).glob("*.wav")):
            if f.stem.startswith("noise_"):
                continue
            w, sr = sf.read(str(f), dtype="float32")
            w16 = soxr.resample(w, sr, 16000).astype(np.float32)
            t = trim_long_pauses(w16)
            if t is None:
                continue
            with torch.inference_mode():
                sc[f.stem] = float(model(torch.from_numpy(t).unsqueeze(0).cuda(), 16000).item())
        scores[d] = sc
        print(f"{Path(d).name:40s} UTMOS {st.mean(sc.values()):.3f}  (n={len(sc)})", flush=True)
    ref = a.dirs[0]
    for d in a.dirs[1:]:
        ids = [k for k in scores[d] if k in scores[ref]]
        m, lo, hi = paired_ci([scores[ref][k] for k in ids], [scores[d][k] for k in ids])
        print(f"{Path(d).name} vs {Path(ref).name}: {m:+.3f} [{lo:+.3f},{hi:+.3f}]")
    (FAST_SUITE_SSD / "fast_suite" / "utmos_report.json").write_text(json.dumps(scores))


def cmd_qe(a):
    """Data check: reference-FREE MetricX (source + candidate only) for the dataset's reference
    translations and for each run's outputs, on the same 200 speech clips. Lower = better."""
    clips = {c["cid"]: c for c in build_suite() if c["kind"] == "speech"}
    ids = sorted(clips)
    import torch
    from transformers import AutoTokenizer, MT5ForConditionalGeneration
    tok = AutoTokenizer.from_pretrained("google/mt5-xl")
    mx = MT5ForConditionalGeneration.from_pretrained("google/metricx-24-hybrid-xl-v2p6", torch_dtype=torch.bfloat16).cuda().eval()

    def qe(cands):
        enc = [tok(f"source: {clips[i]['src']} candidate: {c}", max_length=1536, truncation=True)["input_ids"][:-1]
               for i, c in zip(ids, cands)]
        out = [None] * len(enc)
        order = sorted(range(len(enc)), key=lambda j: len(enc[j]))
        for b in range(0, len(order), 8):
            js = order[b:b + 8]
            batch = tok.pad({"input_ids": [enc[j] for j in js]}, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                o = mx(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                       decoder_input_ids=torch.zeros((len(js), 1), dtype=torch.long, device="cuda"))
            for j, v in zip(js, o.logits[:, 0, 250089].float().cpu().tolist()):
                out[j] = float(min(25.0, max(0.0, v)))
        return out

    res = {"dataset_reference": qe([clips[i]["ref"] for i in ids])}
    for path in a.runs:
        rows = {json.loads(l)["cid"]: json.loads(l) for l in open(path, encoding="utf-8")}
        res[Path(path).stem] = qe([" ".join(w for w, _ in words_with_times(rows[i]["texts"])) for i in ids])
    for name, v in res.items():
        by = {s: st.mean([x for i, x in zip(ids, v) if clips[i]["stratum"] == s]) for s in sorted({c["stratum"] for c in clips.values()})}
        print(f"{name:32s} QE-MetricX {st.mean(v):.3f}  " + " ".join(f"{s}={x:.2f}" for s, x in by.items()))
    base = res["dataset_reference"]
    for name, v in res.items():
        if name != "dataset_reference":
            m, lo, hi = paired_ci(base, v)
            print(f"{name} vs dataset_reference: {m:+.3f} [{lo:+.3f},{hi:+.3f}]")
    (FAST_SUITE_SSD / "fast_suite" / "qe_report.json").write_text(json.dumps(res))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("model_dir"); g.add_argument("out")
    g.add_argument("--temp-text", type=float, default=None); g.add_argument("--temp-audio", type=float, default=None); g.add_argument("--batch", type=int, default=16)
    g.add_argument("--limit", type=int, default=0, help="first N clips only (smoke test)")
    g.add_argument("--greedy", action="store_true", help="temp 0 for audio and text (batching check)")
    g.add_argument("--save-audio", default=None, help="directory for the output wavs (UTMOS check)")
    g.add_argument("--seed-offset", type=int, default=0, help="added to every batch seed (luck-only re-run)")
    u = sub.add_parser("utmos")
    u.add_argument("dirs", nargs="+", help="--save-audio directories; first = reference")
    q = sub.add_parser("qe")
    q.add_argument("runs", nargs="+", help="fast-suite jsonl files to score reference-free")
    s = sub.add_parser("score")
    s.add_argument("runs", nargs="+"); s.add_argument("--metricx", action="store_true"); s.add_argument("--out")
    sub.add_parser("build")
    a = ap.parse_args()
    if a.cmd == "gen":
        cmd_gen(a)
    elif a.cmd == "utmos":
        cmd_utmos(a)
    elif a.cmd == "qe":
        cmd_qe(a)
    elif a.cmd == "score":
        cmd_score(a)
    else:
        clips = build_suite()
        print(len(clips), "clips;", {s: sum(c["stratum"] == s for c in clips) for s in sorted({c["stratum"] for c in clips})})


if __name__ == "__main__":
    main()
