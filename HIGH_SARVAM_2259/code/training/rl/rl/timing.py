"""Audio-based vs text-based timing (SPEC safety item 4), used by dev_eval.py and select.py.

The text-stream timings (fast_suite.clip_metrics: first_word_s, end_offset_s) say when the model *emitted* words;
the audio timings say when a listener *hears* speech. RL rewards act on the text stream, so a policy could move text
earlier without moving the audio. Both are reported side by side, and a checkpoint whose audio end offset improves by
less than half of its text end-offset improvement is flagged; select.py prefers checkpoints where both agree.

Clock (same as fast_suite / the calibrated rebuild): the output chunk decoded at loop k plays from
k * 0.08 + 0.0248 s to (k + 1) * 0.08 + 0.0248 s. Speech = per-frame RMS above SPEECH_RMS (fast_suite's 1e-3).
"""
from __future__ import annotations

import math

FRAME_S, OFFSET_S = 0.08, 0.0248
SPEECH_RMS = 1e-3


def audio_offsets(rms, n_frames: int, thr: float = SPEECH_RMS) -> dict:
    """rms: [(k, rms), ...] as recorded by fast_suite.BatchModel.run; n_frames: input frames (src = n_frames*0.08 s).
    audio_first_s: when the first speech frame starts playing (absolute, like first_word_s);
    audio_end_offset_s: end of the last speech frame minus the end of the input (like end_offset_s)."""
    speech = [k for k, r in rms if r is not None and r > thr]
    if not speech:
        return {"audio_first_s": None, "audio_end_offset_s": None}
    src_s = n_frames * FRAME_S
    return {"audio_first_s": round(speech[0] * FRAME_S + OFFSET_S, 4),
            "audio_end_offset_s": round((speech[-1] + 1) * FRAME_S + OFFSET_S - src_s, 4)}


def _mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else None


def summarize(rows) -> dict:
    """Mean text and audio timings over per-clip metric rows (dicts holding the four keys)."""
    return {k: _mean([r.get(k) for r in rows])
            for k in ("first_word_s", "audio_first_s", "end_offset_s", "audio_end_offset_s")}


def agreement(cand: dict, ref: dict, min_frac: float = 0.5) -> dict:
    """Compare a checkpoint's timing summary against the reference (v9_best on the same clips).
    Improvement = ref - cand (seconds earlier). flag_end: the text end offset improved but the audio end offset
    improved by less than min_frac of it. Start is reported the same way (flag_start), for information."""
    out = {}
    for name, tk, ak in (("end", "end_offset_s", "audio_end_offset_s"), ("start", "first_word_s", "audio_first_s")):
        t = None if cand.get(tk) is None or ref.get(tk) is None else ref[tk] - cand[tk]
        a = None if cand.get(ak) is None or ref.get(ak) is None else ref[ak] - cand[ak]
        flag = bool(t is not None and t > 0 and (a is None or a < min_frac * t))
        out[name] = {"text_improvement_s": None if t is None else round(t, 4),
                     "audio_improvement_s": None if a is None else round(a, 4), "flag": flag}
    out["flag"] = out["end"]["flag"]
    out["agree"] = not out["flag"]
    return out


def preference_key(entry: dict):
    """Sort key for select.py among otherwise feasible candidates: agreeing checkpoints first (stable sort keeps
    the existing score order within each group)."""
    return 0 if entry.get("timing_agreement", {}).get("agree", True) else 1
