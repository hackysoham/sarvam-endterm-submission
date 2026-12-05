"""Low-level audio verification checks, tail/lead-in trimming, and speaking rate analysis."""
from __future__ import annotations

import re
import numpy as np

_PUNCT_FILTER = re.compile(r"[\s।?!.,॥\"'“”‘’()\[\]{}\-]+")


def trim_silence_and_tails(
    y: np.ndarray,
    sr: int = 24000,
    db_thresh: float = -28.0,
    margin_ms: int = 120,
    fade_ms: int = 5,
    lead_silence_ms: int = 50,
    tail_silence_ms: int = 100,
    max_sec: float | None = 60.0,
) -> np.ndarray:
    """Trim low-level tails and lead-ins before ASR check.
    
    Protects unvoiced fricatives (/s/, /ʃ/, /h/, /f/) and aspirated plosives by using
    a -28 dB threshold and 120 ms margin, with 5 ms linear fades and guaranteed digital silence.
    """
    y = np.asarray(y)
    if np.issubdtype(y.dtype, np.integer):  # PCM ints (e.g. int16) -> float in [-1, 1]
        y = y.astype(np.float32) / float(np.iinfo(y.dtype).max + 1)
    if len(y) == 0 or not np.isfinite(y).all():
        return y

    if y.ndim > 1:
        y = y.squeeze()
    if y.ndim > 1:  # multichannel (N, C) or (C, N): average over the channel axis
        y = y.mean(axis=int(np.argmin(y.shape))).astype(np.float32)

    # Compute short-time energy in 20 ms windows (vectorized sliding window)
    frame_len = int(sr * 0.020)
    hop_len = int(sr * 0.010)
    if len(y) < frame_len:
        return y

    frames = np.lib.stride_tricks.sliding_window_view(y, frame_len)[::hop_len]
    rms = np.sqrt(np.mean(frames.astype(np.float32, copy=False)**2, axis=-1) + 1e-12)

    # Reference speech level (90th percentile of RMS)
    ref_rms = float(np.percentile(rms, 90))
    if ref_rms < 1e-3:  # Peak signal must exceed -60 dBFS to treat as speech
        return y

    rms_db = 20.0 * np.log10(rms / (ref_rms + 1e-12))
    speech_frames = np.where(rms_db >= db_thresh)[0]
    if len(speech_frames) == 0:
        return y

    first_frame = speech_frames[0]
    last_frame = speech_frames[-1]

    # Convert frames back to sample indices preserving margin
    start_sample = max(0, first_frame * hop_len - int(sr * (margin_ms / 1000.0)))
    end_sample = min(len(y), (last_frame * hop_len + frame_len) + int(sr * (margin_ms / 1000.0)))

    trimmed = y[start_sample:end_sample].copy()
    if len(trimmed) == 0:
        return y

    # Apply 5 ms linear fade-in and fade-out to prevent boundary clicks
    fade_len = int(sr * (fade_ms / 1000.0))
    if len(trimmed) > 2 * fade_len and fade_len > 0:
        fade_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        fade_out = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        trimmed[:fade_len] *= fade_in
        trimmed[-fade_len:] *= fade_out

    # Add digital silence lead (50 ms) and tail (100 ms)
    lead_silence = np.zeros(int(sr * (lead_silence_ms / 1000.0)), dtype=np.float32)
    tail_silence = np.zeros(int(sr * (tail_silence_ms / 1000.0)), dtype=np.float32)

    # Safely truncate speech before tail padding if max_sec is configured
    if max_sec is not None:
        max_trimmed_len = max(0, int(sr * max_sec) - len(lead_silence) - len(tail_silence))
        if len(trimmed) > max_trimmed_len:
            trimmed = trimmed[:max_trimmed_len]
            if fade_len > 0 and len(trimmed) > fade_len:
                trimmed[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

    return np.concatenate([lead_silence, trimmed, tail_silence])


def check_speaking_rate(
    gen_text: str,
    gen_dur: float,
    ref_text: str,
    ref_dur: float,
    bounds: tuple[float, float] = (0.5, 1.8),
    lead_tail_silence_sec: float = 0.0,
) -> tuple[bool, float, str]:
    """Check speaking rate ratio (characters/sec) of generated audio against reference audio.
    
    Filters punctuation, accounts for digital silence padding, and protects short utterances.
    """
    if gen_dur <= 0.0 or ref_dur <= 0.0:
        return False, 0.0, "duration <= 0"

    # Strip whitespace and punctuation marks to measure pure speech character rate
    gen_clean = _PUNCT_FILTER.sub("", gen_text)
    ref_clean = _PUNCT_FILTER.sub("", ref_text)

    gen_chars = len(gen_clean)
    ref_chars = len(ref_clean)

    if ref_chars == 0 or gen_chars == 0:
        return True, 1.0, "empty text"

    # For short utterances (<12 chars), relax bounds to accommodate syllable onset variation
    lo, hi = bounds
    if gen_chars < 12:
        lo = 0.35
        hi = 2.2

    # Adjust generated duration by removing known digital silence padding (150 ms)
    eff_gen_dur = max(0.1, gen_dur - lead_tail_silence_sec)
    eff_ref_dur = max(0.1, ref_dur)

    gen_rate = gen_chars / eff_gen_dur
    ref_rate = ref_chars / eff_ref_dur
    ratio = gen_rate / ref_rate  # ref_rate > 0: ref_chars > 0 and eff_ref_dur >= 0.1

    if ratio < lo:
        return False, ratio, f"speaking rate ratio {ratio:.2f} < {lo:.2f} (too slow)"
    if ratio > hi:
        return False, ratio, f"speaking rate ratio {ratio:.2f} > {hi:.2f} (too fast)"

    return True, ratio, "ok"


def is_silent_or_invalid_len(
    y: np.ndarray,
    sr: int = 24000,
    min_sec: float = 0.3,
    max_sec: float = 60.0,
) -> tuple[bool, str]:
    """Check if audio contains NaN/Inf, is silent, or duration is outside acceptable bounds."""
    if len(y) == 0:
        return True, "audio is empty (0 samples)"
    if not np.isfinite(y).all():
        return True, "audio contains NaN or Inf values"
    dur = len(y) / sr
    if dur < min_sec:
        return True, f"audio duration {dur:.2f}s < minimum {min_sec}s"
    if dur > max_sec:
        return True, f"audio duration {dur:.2f}s > maximum {max_sec}s"
    if np.max(np.abs(y)) < 1e-4:
        return True, "audio is completely silent"
    return False, "ok"
