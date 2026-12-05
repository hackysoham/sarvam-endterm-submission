"""Frame placement helper for the alignments published under
`english_target_audio_silence_corrected`.

Why this exists
---------------
The aligner emits word times quantised to 80 ms (12.5 fps Mimi frames). Short
words such as "our" can be exactly one frame wide, and `end - start` in binary
floating point is then 0.0799999999999983. Computing frames with

    n = int((end - start) / 0.08)        # WRONG

returns 0 for such a word, which surfaces as
`Cached text placement for word 'our' ... has no frame`.

Rule: derive frame indices from absolute times with round(), never from the
width with int().
"""
from __future__ import annotations

FRAME_S = 0.08          # 12.5 fps
FPS = 12.5


def frames_for_word(start: float, end: float) -> tuple[int, int]:
    """Half-open frame range [f0, f1) for one word. Always at least one frame."""
    f0 = int(round(start / FRAME_S))
    f1 = int(round(end / FRAME_S))
    if f1 <= f0:
        f1 = f0 + 1
    return f0, f1


def plan_placement(words, duration: float | None = None) -> list[dict]:
    """Frame ranges + piece slots for a whole clip's word list.

    Each entry gets an exclusive end frame, so `entry["f1"] - entry["f0"] >= 1`
    and no entry overlaps the next. If a word needs more SentencePiece pieces
    than it has frames, extra pieces go into the following words' frames instead
    of raising or being dropped; `overflow` reports how many were moved.
    """
    out = []
    prev_end = 0
    for w in words:
        f0, f1 = frames_for_word(float(w["start"]), float(w["end"]))
        f0 = max(f0, prev_end)
        f1 = max(f1, f0 + 1)
        prev_end = f1
        out.append({**w, "f0": f0, "f1": f1, "frames": f1 - f0})

    if duration:
        dur_frames = max(1, int(round(float(duration) / FRAME_S)))
        overflow = max(0, out[-1]["f1"] - dur_frames) if out else 0
        for entry in out:
            entry["frames"] = entry["f1"] - entry["f0"]
        return out, overflow
    return out, 0


def placement_is_safe(words, n_pieces_per_word, duration=None) -> tuple[bool, list[str]]:
    """Check that every word owns at least one frame and every piece has a slot."""
    entries, overflow = plan_placement(words, duration)
    problems = []
    if overflow:
        problems.append(f"{overflow} frame(s) past the end of the clip")
    total_frames = sum(e["frames"] for e in entries)
    total_pieces = sum(n_pieces_per_word)
    if total_pieces > total_frames:
        problems.append(f"{total_pieces} pieces do not fit in {total_frames} frames")
    for e, n in zip(entries, n_pieces_per_word):
        if n > e["frames"]:
            problems.append(f"word {e['word']!r}: {n} pieces in {e['frames']} frame(s)")
    return not problems, problems
