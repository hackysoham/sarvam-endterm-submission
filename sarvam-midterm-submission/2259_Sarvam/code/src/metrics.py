"""Per-clip quality metrics for metrics.csv.

Design rule: maximise reliable information per unit of compute. Everything here
is NumPy only, reuses outputs the pipeline already produced (word timings,
transcripts, translations) and costs a few milliseconds per clip. A metric that
cannot be computed (no reference text, no audio) is None, never a guess.

Kept from the HAA component list, and why:
  ffprobe / format checks      -> soundfile header (sample rate, channels, subtype)
  NumPy/SciPy audio stats      -> level, clipping, DC, crest, silence, SNR estimate, spectrum
  Silero VAD                   -> replaced by frame-energy VAD + the aligner's word times (no model)
  ASR WER                      -> WER/CER, only when a human/seed reference text exists
  IndicLID                     -> replaced by Devanagari/Latin/digit character ratios (exact, free)
Dropped (heavy or redundant here): Stanza, NER, Praat, openSMILE, pyannote,
ECAPA, NISQA/DNSMOS. Speaker/MOS models cost a GPU pass per clip and add little
beyond the checks above for single-speaker 10-60 s clips.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

METRICS_VERSION = 2
SILENCE_DBFS = -45.0        # same floor as preprocessing
FRAME_S, HOP_S = 0.025, 0.010
PAUSE_MIN_S = 0.25
_FLOOR_DB = -90.0

COLUMNS = [
    # identity
    "id", "corpus", "synthetic", "translation_method",
    # audio / format
    "duration_s", "sample_rate", "channels", "subtype",
    "rms_dbfs", "peak_dbfs", "crest_db", "clipping_ratio", "dc_offset",
    "snr_db_est", "silence_ratio", "lead_silence_s", "trail_silence_s",
    "spectral_centroid_hz", "rolloff95_hz", "spectral_flatness", "zcr",
    "speech_level_dbfs", "noise_floor_dbfs", "dynamic_range_db", "hf_energy_ratio",
    "f0_median_hz", "f0_range_semitones", "voiced_ratio",
    # speech timing (from aligner)
    "n_words", "speech_rate_wps", "articulation_rate_wps", "speech_span_s",
    "speech_coverage", "n_pauses", "mean_pause_s", "max_pause_s", "pause_ratio",
    "mean_word_dur_s", "word_dur_cv", "longest_run_s", "zero_dur_words", "align_uniform", "word_times_ok",
    # Hindi text
    "n_sentences", "hi_chars", "devanagari_ratio", "latin_chars", "digit_chars",
    "final_punct_ok", "punct_per_word", "repeat_trigram_ratio",
    "unique_word_ratio", "avg_word_len", "hi_chars_per_s",
    # reference-based (None without reference)
    "ref_available", "wer", "cer",
    # translation
    "n_en_words", "en_hi_word_ratio", "n_en_alt", "en_devanagari_chars",
    "translated", "en_equals_alt", "en_words_per_s", "en_alt_diversity",
    "en_starts_upper", "en_ends_punct",
    # summary
    "qc_flags", "quality_grade",
]


# ---------------------------------------------------------------- text helpers
def _norm_tokens(text: str) -> list[str]:
    """Lowercase, drop punctuation (incl. danda), split on whitespace."""
    kept = "".join(
        " " if (unicodedata.category(c).startswith("P") or c in "।॥") else c
        for c in text.lower()
    )
    return kept.split()


def _edit_distance(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def wer_cer(reference: str, hypothesis: str) -> tuple[float | None, float | None]:
    ref, hyp = _norm_tokens(reference), _norm_tokens(hypothesis)
    if not ref:
        return None, None
    wer = _edit_distance(ref, hyp) / len(ref)
    rc, hc = list("".join(ref)), list("".join(hyp))
    cer = _edit_distance(rc, hc) / len(rc) if rc else None
    return round(wer, 4), (round(cer, 4) if cer is not None else None)


def _script_counts(text: str) -> tuple[int, int, int, int]:
    dev = lat = dig = letters = 0
    for c in text:
        o = ord(c)
        if 0x0900 <= o <= 0x097F:
            dev += 1
        elif c.isascii() and c.isalpha():
            lat += 1
        if c.isdigit():
            dig += 1
        if c.isalpha() or 0x0900 <= o <= 0x097F:
            letters += 1
    return dev, lat, dig, letters


# --------------------------------------------------------------- audio helpers
def _db(x: np.ndarray | float) -> np.ndarray | float:
    return 20.0 * np.log10(np.maximum(x, 1e-9))


def audio_metrics(wav_path: Path) -> dict[str, Any]:
    info = sf.info(str(wav_path))
    y, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    y = y.mean(axis=1) if y.shape[1] > 1 else y[:, 0]
    out: dict[str, Any] = {
        "sample_rate": sr, "channels": info.channels, "subtype": info.subtype,
    }
    n = len(y)
    if n < int(FRAME_S * sr) * 2:
        return out
    rms = float(np.sqrt(np.mean(y ** 2)))
    peak = float(np.max(np.abs(y)))
    out.update(
        rms_dbfs=round(float(_db(rms)), 2),
        peak_dbfs=round(float(_db(peak)), 2),
        crest_db=round(float(_db(peak) - _db(rms)), 2),
        clipping_ratio=round(float(np.mean(np.abs(y) >= 0.999)), 6),
        dc_offset=round(float(np.mean(y)), 6),
        zcr=round(float(np.mean(np.abs(np.diff(np.signbit(y).astype(np.int8))))), 4),
    )

    fl, hop = int(FRAME_S * sr), int(HOP_S * sr)
    frames = np.lib.stride_tricks.sliding_window_view(y, fl)[::hop]
    f_db = _db(np.sqrt(np.mean(frames ** 2, axis=1)))
    f_db = np.maximum(f_db, _FLOOR_DB)
    silent = f_db < SILENCE_DBFS
    out["silence_ratio"] = round(float(np.mean(silent)), 4)
    voiced = np.flatnonzero(~silent)
    if voiced.size:
        out["lead_silence_s"] = round(float(voiced[0] * HOP_S), 3)
        out["trail_silence_s"] = round(float((len(f_db) - 1 - voiced[-1]) * HOP_S), 3)
        # Percentile SNR: loud frames (p90) vs quiet frames (p10). An estimate,
        # not a clean-reference SNR; digital silence saturates it at the floor.
        out["speech_level_dbfs"] = round(float(_db(np.sqrt(np.mean(frames[voiced] ** 2)))), 2)
        out["noise_floor_dbfs"] = round(float(np.percentile(f_db, 10)), 2)
        out["dynamic_range_db"] = round(float(np.percentile(f_db, 95) - np.percentile(f_db, 5)), 2)
        out["snr_db_est"] = round(float(np.percentile(f_db, 90) - np.percentile(f_db, 10)), 2)

        # Average spectrum over voiced frames only.
        idx = voiced[:: max(1, voiced.size // 200)]          # <=200 frames: cheap
        n_fft = 1024
        seg = np.stack([y[i * hop : i * hop + n_fft] for i in idx if i * hop + n_fft <= n])
        if seg.size:
            spec = np.abs(np.fft.rfft(seg * np.hanning(n_fft), axis=1)) ** 2
            p = spec.mean(axis=0) + 1e-12
            freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
            out["spectral_centroid_hz"] = round(float((freqs * p).sum() / p.sum()), 1)
            out["rolloff95_hz"] = round(float(freqs[np.searchsorted(np.cumsum(p) / p.sum(), 0.95)]), 1)
            out["hf_energy_ratio"] = round(float(p[freqs >= 4000].sum() / p.sum()), 5)
            out["spectral_flatness"] = round(float(np.exp(np.mean(np.log(p))) / np.mean(p)), 5)
        out.update(_pitch(y, sr, voiced, hop))
    return out


def _pitch(y: np.ndarray, sr: int, voiced: np.ndarray, hop: int) -> dict[str, Any]:
    """Median F0 and range from autocorrelation on <=120 voiced frames (60-400 Hz)."""
    out: dict[str, Any] = {"voiced_ratio": None, "f0_median_hz": None, "f0_range_semitones": None}
    n_fft = int(0.04 * sr)
    lo, hi = int(sr / 400), int(sr / 60)
    idx = voiced[:: max(1, voiced.size // 120)]
    f0 = []
    tried = 0
    for i in idx:
        a = i * hop
        if a + n_fft > len(y):
            continue
        tried += 1
        x = y[a : a + n_fft] - y[a : a + n_fft].mean()
        e = float(x @ x)
        if e <= 1e-8:
            continue
        ac = np.correlate(x, x, "full")[n_fft - 1 :]
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[lag] / e > 0.45:  # clearly periodic = voiced
            f0.append(sr / lag)
    if tried:
        out["voiced_ratio"] = round(len(f0) / tried, 3)
    if len(f0) >= 5:
        f = np.array(f0)
        out["f0_median_hz"] = round(float(np.median(f)), 1)
        out["f0_range_semitones"] = round(float(12 * np.log2(np.percentile(f, 95) / np.percentile(f, 5))), 2)
    return out


# --------------------------------------------------------------- timing helpers
def _longest_run(starts: np.ndarray, ends: np.ndarray) -> float:
    """Longest stretch of speech with no pause >= PAUSE_MIN_S."""
    best, run_start = 0.0, starts[0]
    for i in range(1, len(starts)):
        if starts[i] - ends[i - 1] >= PAUSE_MIN_S:
            best, run_start = max(best, ends[i - 1] - run_start), starts[i]
    return max(best, ends[-1] - run_start)


def timing_metrics(words: list[dict], duration: float) -> dict[str, Any]:
    out: dict[str, Any] = {"n_words": len(words)}
    if not words or duration <= 0:
        return out
    starts = np.array([w["start"] for w in words], dtype=float)
    ends = np.array([w["end"] for w in words], dtype=float)
    durs = ends - starts
    gaps = starts[1:] - ends[:-1]
    pauses = gaps[gaps >= PAUSE_MIN_S]
    span = float(ends[-1] - starts[0])
    speech = float(durs.sum())
    out.update(
        speech_rate_wps=round(len(words) / duration, 3),
        articulation_rate_wps=round(len(words) / speech, 3) if speech > 0 else None,
        speech_span_s=round(span, 3),
        speech_coverage=round(span / duration, 4),
        n_pauses=int(pauses.size),
        mean_pause_s=round(float(pauses.mean()), 3) if pauses.size else 0.0,
        max_pause_s=round(float(gaps.max()), 3) if gaps.size else 0.0,
        pause_ratio=round(float(pauses.sum()) / duration, 4),
        mean_word_dur_s=round(float(durs.mean()), 3),
        word_dur_cv=round(float(durs.std() / durs.mean()), 3) if durs.mean() > 0 else None,
        longest_run_s=round(float(_longest_run(starts, ends)), 2),
        zero_dur_words=int(np.sum(durs <= 0)),
        # Uniform fallback timeline: every word the same length, no gaps.
        align_uniform=bool(len(words) > 3 and np.ptp(durs) < 0.02 and np.all(np.abs(gaps) < 0.02)),
        word_times_ok=bool(np.all(durs >= 0) and np.all(gaps >= -0.02) and ends[-1] <= duration + 0.05),
    )
    return out


# ------------------------------------------------------------------- one clip
def clip_metrics(record: dict, wav_path: Path | None, reference: str | None = None) -> dict[str, Any]:
    src = record.get("source") or {}
    sents = record.get("sentences") or []
    words = record.get("hi_words") or []
    duration = float(record.get("duration") or 0.0)
    hi = " ".join(s.get("hi_text") or "" for s in sents).strip()
    en = " ".join(s.get("en_text") or "" for s in sents).strip()
    alts = [a for s in sents for a in (s.get("en_alt") or [])]

    m: dict[str, Any] = {c: None for c in COLUMNS}
    m.update(
        id=record.get("id"), corpus=src.get("corpus"), synthetic=src.get("synthetic"),
        translation_method=record.get("translation_method"), duration_s=round(duration, 2),
    )
    if wav_path is not None and Path(wav_path).exists():
        m.update(audio_metrics(Path(wav_path)))
    m.update(timing_metrics(words, duration))

    dev, lat, dig, letters = _script_counts(hi)
    n_hi_words = len(hi.split())
    toks = _norm_tokens(hi)
    tri = list(zip(toks, toks[1:], toks[2:]))
    m.update(
        n_sentences=len(sents), hi_chars=len(hi),
        devanagari_ratio=round(dev / letters, 4) if letters else None,
        latin_chars=lat, digit_chars=dig,
        final_punct_ok=all((s.get("hi_text") or "").rstrip().endswith(("।", "?", "!", "॥")) for s in sents) if sents else None,
        punct_per_word=round(sum(unicodedata.category(c).startswith("P") or c in "।॥" for c in hi) / n_hi_words, 3) if n_hi_words else None,
        repeat_trigram_ratio=round(1 - len(set(tri)) / len(tri), 4) if tri else 0.0,
        unique_word_ratio=round(len(set(toks)) / len(toks), 3) if toks else None,
        avg_word_len=round(sum(map(len, toks)) / len(toks), 2) if toks else None,
        hi_chars_per_s=round(len(hi) / duration, 2) if duration else None,
    )

    m["ref_available"] = bool(reference and reference.strip())
    if m["ref_available"]:
        m["wer"], m["cer"] = wer_cer(reference, hi)

    en_words = en.split()
    m.update(
        n_en_words=len(en_words),
        en_hi_word_ratio=round(len(en_words) / n_hi_words, 3) if n_hi_words and en_words else None,
        n_en_alt=len(alts),
        en_devanagari_chars=_script_counts(en)[0],
        translated=bool(en_words),
        en_equals_alt=bool(alts and en in alts),
        en_words_per_s=round(len(en_words) / duration, 3) if duration and en_words else None,
        en_alt_diversity=_alt_diversity(alts),
        en_starts_upper=en[:1].isupper() if en else None,
        en_ends_punct=en.rstrip().endswith((".", "?", "!")) if en else None,
    )
    flags = _flags(m)
    m["qc_flags"] = ";".join(flags)
    m["quality_grade"] = grade(flags)
    return m


def _alt_diversity(alts: list[str]) -> float | None:
    """Mean pairwise word-set distance between alternatives (0 = identical, 1 = disjoint)."""
    sets = [set(a.lower().split()) for a in alts if a.strip()]
    if len(sets) < 2:
        return None
    d = [1 - len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1 :]]
    return round(sum(d) / len(d), 3)


MAJOR_FLAGS = {
    "clipping", "bad_sample_rate", "not_mono", "align_fallback", "bad_word_times",
    "latin_or_digits_in_hi", "repetition_loop", "high_wer", "untranslated", "hindi_in_english",
}


def grade(flags: list[str]) -> str:
    """A = no flags, B = only minor flags, C = any major flag."""
    if not flags:
        return "A"
    return "C" if MAJOR_FLAGS & set(flags) else "B"


def _flags(m: dict) -> list[str]:
    """Actionable problems, each from a transparent threshold."""
    f = []
    def has(k): return m.get(k) is not None
    if has("clipping_ratio") and m["clipping_ratio"] > 0.001: f.append("clipping")
    if has("rms_dbfs") and m["rms_dbfs"] < -40: f.append("too_quiet")
    if has("snr_db_est") and m["snr_db_est"] < 15: f.append("low_snr")
    if has("silence_ratio") and m["silence_ratio"] > 0.5: f.append("mostly_silence")
    if has("sample_rate") and m["sample_rate"] != 24000: f.append("bad_sample_rate")
    if has("channels") and m["channels"] != 1: f.append("not_mono")
    if m.get("align_uniform"): f.append("align_fallback")
    if has("speech_coverage") and m["speech_coverage"] >= 0.999: f.append("word_edges_pinned")
    if m.get("word_times_ok") is False: f.append("bad_word_times")
    if has("speech_rate_wps") and not 0.8 <= m["speech_rate_wps"] <= 6.0: f.append("odd_speech_rate")
    if (m.get("latin_chars") or 0) > 0 or (m.get("digit_chars") or 0) > 0: f.append("latin_or_digits_in_hi")
    if m.get("final_punct_ok") is False: f.append("no_final_punct")
    if has("repeat_trigram_ratio") and m["repeat_trigram_ratio"] > 0.3: f.append("repetition_loop")
    if has("wer") and m["wer"] > 0.5: f.append("high_wer")
    if has("en_words_per_s") and m["en_words_per_s"] > 4.5: f.append("english_too_fast")
    if has("hf_energy_ratio") and m["hf_energy_ratio"] < 1e-5: f.append("band_limited")
    if m.get("translated") is False: f.append("untranslated")
    if (m.get("en_devanagari_chars") or 0) > 0: f.append("hindi_in_english")
    if has("en_hi_word_ratio") and not 0.5 <= m["en_hi_word_ratio"] <= 2.5: f.append("odd_length_ratio")
    return f


# ---------------------------------------------------------------------- batch
def config_hash(record: dict, wav_path: Path | None, reference: str | None) -> str:
    """Cache key: record content + audio identity + reference + metric version."""
    h = hashlib.sha1()
    h.update(str(METRICS_VERSION).encode())
    h.update(json.dumps(record, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    if wav_path is not None and Path(wav_path).exists():
        st = Path(wav_path).stat()
        h.update(f"{st.st_size}:{st.st_mtime_ns}".encode())
    h.update((reference or "").encode("utf-8"))
    return h.hexdigest()


def compute_all(
    outputs: Path,
    references: dict[str, str] | None = None,
    cache_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Metrics for every clip record in outputs/*.json, reusing cached rows."""
    references = references or {}
    cache: dict[str, dict] = {}
    if cache_path and cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}
    rows, fresh = [], {}
    for p in sorted(outputs.glob("*.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(rec, dict) or not isinstance(rec.get("sentences"), list) or not rec["sentences"]:
            continue
        wav = outputs / "preprocessed" / f"{p.stem}.wav"
        ref = references.get(p.stem)
        key = config_hash(rec, wav, ref)
        row = cache.get(p.stem, {}).get("row") if cache.get(p.stem, {}).get("key") == key else None
        if row is None:
            row = clip_metrics(rec, wav, ref)
        fresh[p.stem] = {"key": key, "row": row}
        rows.append(row)
    if cache_path:
        cache_path.write_text(json.dumps(fresh, ensure_ascii=False), encoding="utf-8")
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Dataset-level view for metrics_summary.json: totals, quantiles, flag and grade counts."""
    out: dict[str, Any] = {"clips": len(rows)}
    out["hours"] = round(sum(r.get("duration_s") or 0 for r in rows) / 3600, 3)
    out["grades"] = {g: sum(r.get("quality_grade") == g for r in rows) for g in "ABC"}
    flags: dict[str, int] = {}
    for r in rows:
        for fl in filter(None, (r.get("qc_flags") or "").split(";")):
            flags[fl] = flags.get(fl, 0) + 1
    out["flag_counts"] = dict(sorted(flags.items(), key=lambda kv: -kv[1]))
    q: dict[str, dict] = {}
    for c in COLUMNS:
        v = [r[c] for r in rows if isinstance(r.get(c), (int, float)) and not isinstance(r.get(c), bool)]
        if v:
            a = np.array(v, dtype=float)
            q[c] = {"n": len(v), "mean": round(float(a.mean()), 4), "p5": round(float(np.percentile(a, 5)), 4),
                    "median": round(float(np.median(a)), 4), "p95": round(float(np.percentile(a, 95)), 4)}
    out["metrics"] = q
    return out
