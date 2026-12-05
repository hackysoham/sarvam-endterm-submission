"""Standalone word aligner: audio + transcript in, word timings out.

Thin wrapper over `src.align_cli`, which is the single implementation used by
the `sarvam-align` console script as well. Keeping one code path means the
timings here are the same `hi_words` the dataset pipeline and manifest use
(`src/aligner/vakyansh.py`, `src/transcripts.py`).

Open models only (Vakyansh wav2vec2 CTC + torchaudio forced_align), no API
calls, no ASR, no translation.

usage:
  one clip:   uv run python -m scripts.align --audio clip.wav --text "हिंदी वाक्य।"
  a folder:   uv run python -m scripts.align --audio clips/ --transcripts transcripts.jsonl
              (or --transcripts dir/ holding <clip stem>.txt files)
Output: JSONL, one {"id", "audio", "duration", "hi_words": [...]} per clip
(stdout, or --out FILE). Add --strict to fail on a uniform fallback timeline.
"""
from __future__ import annotations

import sys

from src.align_cli import main

if __name__ == "__main__":
    sys.exit(main())
