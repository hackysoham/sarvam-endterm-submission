from __future__ import annotations

import torch
import pytest

from src.asr.indic_transcribe import (
    CHUNK_HARD_MAX,
    CHUNK_TARGET,
    _collapse_repeats,
    _repetition,
    split_on_silence,
)
from src.aligner.vakyansh import VakyanshAligner


def test_split_on_silence_short_audio() -> None:
    # 10s audio at 16kHz
    sr = 16000
    wav = torch.zeros(10 * sr)
    chunks = split_on_silence(wav, sr=sr, target=25.0, hard_max=30.0)
    assert len(chunks) == 1
    assert chunks[0] == (0, 10 * sr)


def test_split_on_silence_long_audio_guarantees_chunk_max() -> None:
    # 75s audio at 16kHz with silence inserted every 20s
    sr = 16000
    total_sec = 75
    wav = torch.randn(total_sec * sr) * 0.5

    # Insert 1s silence at 22s, 44s, 66s
    for pause_s in [22, 44, 66]:
        wav[pause_s * sr : (pause_s + 1) * sr] = 0.0

    chunks = split_on_silence(wav, sr=sr, target=25.0, hard_max=30.0)
    assert len(chunks) >= 3

    # Verify coverage and boundary constraints
    assert chunks[0][0] == 0
    assert chunks[-1][1] == total_sec * sr

    for i in range(len(chunks) - 1):
        assert chunks[i][1] == chunks[i + 1][0]  # continuous

    for start, end in chunks:
        duration_s = (end - start) / sr
        assert duration_s <= CHUNK_HARD_MAX + 1e-4, f"Chunk duration {duration_s} exceeds {CHUNK_HARD_MAX}s"


def test_repetition_detection_and_collapse() -> None:
    normal_text = "शहर के लिए निकले जब दोनों भाई कुछ पैसा बचत करके माता पिता को देते थे".split()
    assert _repetition(normal_text, n=4) < 0.2

    # Looped text repeating the same phrase 6 times
    phrase = ["नमस्ते", "जी", "कैसे", "हैं"]
    looped_text = phrase * 6
    assert _repetition(looped_text, n=4) >= 0.5

    collapsed = _collapse_repeats(looped_text, keep=2, max_n=4)
    assert len(collapsed) < len(looped_text)
    assert collapsed == phrase * 2


def test_aligner_fallback() -> None:
    aligner = VakyanshAligner()
    words = ["यह", "एक", "परीक्षण", "है"]
    duration = 4.0
    spans = aligner._fallback_align(words, duration)
    assert len(spans) == 4
    assert spans[0].word == "यह"
    assert spans[0].start == 0.0
    assert spans[-1].end == 4.0
    for i in range(len(spans) - 1):
        assert spans[i].end == spans[i + 1].start
