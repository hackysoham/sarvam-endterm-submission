"""Given transcripts (evaluation input): audio + transcript in, no ASR.

The evaluators supply 24 kHz mono WAV clips with their transcripts. For those clips
the pipeline skips ASR (and Cadence, since a supplied transcript already ends in
sentence-final punctuation) and force-aligns the supplied text directly.
"""
from __future__ import annotations

import json
import string
from pathlib import Path

from src.normalizer import ensure_sentence_final_punctuation, normalize_indic_verbatim
from src.schema import Transcript, WordOut

# Punctuation removed from the edges of each word before alignment, so hi_words
# carry bare words. Checked against the released manifest: the words of every
# record's hi_text, split this way, equal its hi_words (40,730 of 40,732).
WORD_EDGE_PUNCT = string.punctuation + "।॥“”‘’…–—"

TEXT_KEYS = ("text", "transcript", "hi_text")


def words_from_transcript(text: str) -> list[str]:
    """Whitespace tokens with edge punctuation stripped; empty tokens dropped."""
    return [w for w in (t.strip(WORD_EDGE_PUNCT) for t in text.split()) if w]


def given_transcript_inputs(text: str) -> tuple[str, Transcript]:
    """(hi text, aligner input) for a supplied transcript: the text normalised exactly
    as Phase 2 normalises Cadence output, and its bare words for the aligner."""
    hi = ensure_sentence_final_punctuation(normalize_indic_verbatim(text))
    return hi, Transcript(text=" ".join(words_from_transcript(hi)))


def clamp_words(words: list[WordOut], duration: float) -> list[WordOut]:
    """Keep word times inside the clip (2-decimal rounding can overshoot by a few ms)."""
    out = []
    for w in words:
        start = min(max(0.0, w.start), duration)
        out.append(WordOut(w=w.w, start=start, end=min(max(start, w.end), duration)))
    return out


def load_transcripts(path: Path) -> dict[str, str]:
    """Map clip stem -> transcript.

    Accepts either a directory of <stem>.txt files, or a JSONL file whose lines have
    an "id" or "audio" key plus one of "text" / "transcript" / "hi_text"
    (a released manifest.jsonl works as-is: its sentences' hi_text are joined).
    """
    out: dict[str, str] = {}
    if path.is_dir():
        for p in sorted(path.rglob("*.txt")):
            out[p.stem] = p.read_text(encoding="utf-8").strip()
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        text = next((rec[k] for k in TEXT_KEYS if isinstance(rec.get(k), str)), None)
        if text is None and rec.get("sentences"):
            text = " ".join(s.get("hi_text", "") for s in rec["sentences"])
        if text is None:
            continue
        for key in (rec.get("id"), rec.get("audio")):
            if key:
                out[Path(str(key)).stem] = text.strip()
    return out
