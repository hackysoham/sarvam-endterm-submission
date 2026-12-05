"""Tests for the rebuilt Vakyansh CTC forced aligner.

Covers the three defects fixed over the legacy implementation:

* the CTC blank ID is calibrated per checkpoint instead of being assumed to be
  ``pad_token_id``;
* words are mapped by target index, not by counting ``|`` separators, and no
  artificial edge separators pin the first/last word to the clip edges;
* failures are explicit (``status="failed"``) instead of a silently uniform
  timeline, and OOV words are excluded rather than aligned as ``<unk>``.

The real-checkpoint tests skip when the model is not available locally; run
``uv run pytest tests/test_aligner.py`` after ``scripts/download_models.py``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
import torchaudio.functional as TAF

from src.align_cli import align_pair
from src.aligner.normalization import normalize_for_alignment
from src.aligner.vakyansh import VakyanshAligner
from src.aligner.viterbi import ctc_forced_align, merge_tokens
from src.preprocessing import AudioLoadError, load_audio
from src.schema import Alignment, Transcript, WordSpan

MODEL_DIR = Path("models/vakyansh-wav2vec2-hindi-him-4200")

# A small hand-built slice of the Vakyansh Hindi vocab, used by the
# model-free unit tests so they do not depend on a downloaded tokenizer.
VOCAB: dict[str, int] = {
    "<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "|": 4,
    "न": 39, "म": 44, "स": 51, "्": 66, "त": 35, "े": 61,
    "द": 37, "ु": 57, "ि": 55, "य": 45, "ा": 54,
    "क": 20, "़": 53, "श": 49, "र": 46, "ी": 56, "ष": 50, "ल": 48,
}


def _emission(frames: list[int], vocab_size: int = 67) -> torch.Tensor:
    logits = torch.full((1, len(frames), vocab_size), -10.0, dtype=torch.float32)
    for t, tok in enumerate(frames):
        logits[0, t, tok] = 10.0
    return torch.nn.functional.log_softmax(logits, dim=-1)


# ---------------------------------------------------------------------------
# CTC Viterbi: agreement with torchaudio and blank sensitivity
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not hasattr(TAF, "forced_align"), reason="torchaudio too old")
def test_viterbi_matches_torchaudio() -> None:
    torch.manual_seed(42)
    T, C = 40, 20
    lp = torch.nn.functional.log_softmax(torch.randn(1, T, C), dim=-1)
    targets = torch.tensor([[5, 6, 6, 4, 7, 8]], dtype=torch.int32)
    il = torch.tensor([T], dtype=torch.int32)
    tl = torch.tensor([targets.shape[1]], dtype=torch.int32)

    ta_tok, ta_sc = TAF.forced_align(lp, targets, input_lengths=il, target_lengths=tl, blank=0)
    vi_tok, vi_sc = ctc_forced_align(lp, targets, input_lengths=il, target_lengths=tl, blank=0)

    assert torch.equal(ta_tok.cpu(), vi_tok.cpu())
    assert torch.allclose(ta_sc.cpu(), vi_sc.cpu(), atol=1e-5)

    ta_spans = TAF.merge_tokens(ta_tok[0], ta_sc[0], blank=0)
    vi_spans = merge_tokens(vi_tok[0], vi_sc[0], blank=0)
    assert len(ta_spans) == len(vi_spans) == targets.shape[1]
    for a, b in zip(ta_spans, vi_spans):
        assert (int(a.token), int(a.start), int(a.end)) == (b.token, b.start, b.end)


def test_viterbi_blank_choice_matters_on_silence_edges() -> None:
    # 10 leading blanks, word1 [20,20,21], sep, 0, word2 [22,0,22], 10 trailing blanks
    frames = [0] * 10 + [20, 20, 21, 0, 4, 0, 22, 0, 22] + [0] * 10
    lp = _emission(frames)
    targets = torch.tensor([[20, 21, 4, 22, 22]], dtype=torch.int32)

    tok_ok, sc_ok = ctc_forced_align(lp, targets, blank=0)
    spans = merge_tokens(tok_ok[0], sc_ok[0], blank=0)
    assert len(spans) == 5
    assert spans[0].start == 10  # after leading silence, not pinned to frame 0
    assert spans[-1].end == 19  # before trailing silence, not pinned to clip end
    assert spans[3].token == 22 and spans[4].token == 22  # repeated labels stay separate

    _, sc_bad = ctc_forced_align(lp, targets, blank=1)
    assert float(sc_ok.sum()) > -1.0
    assert float(sc_bad.sum()) < -100.0


def test_viterbi_impossible_path_raises() -> None:
    lp = _emission([0, 0, 0])
    targets = torch.tensor([[20, 20, 20]], dtype=torch.int32)  # needs >= 5 frames
    with pytest.raises(RuntimeError):
        ctc_forced_align(lp, targets, blank=0)


# ---------------------------------------------------------------------------
# Normalisation: preserve originals, never feed <unk>
# ---------------------------------------------------------------------------


def test_normalization_preserves_original_words_and_marks_oov() -> None:
    text = "नमस्ते, क़िला very 2024 ऩया ।"
    norm = normalize_for_alignment(text, vocab=VOCAB, unk_token_id=3)

    assert norm.original_text == text
    assert [w.original_word for w in norm.words] == text.split()

    assert norm.words[0].status == "ok"
    assert norm.words[0].alignment_word == "नमस्ते"  # edge punctuation stripped internally

    # NFC decomposes the precomposed nukta so क़ aligns as क + ़
    assert norm.words[1].status == "ok"

    assert norm.words[2].status == "oov"
    assert norm.words[2].oov_chars == ["v", "e", "r", "y"]
    assert norm.words[3].status == "oov"
    assert norm.words[3].oov_chars == ["2", "0", "2", "4"]
    assert norm.words[4].status == "oov"
    assert norm.words[4].oov_chars == ["ऩ"]
    assert norm.words[5].status == "punctuation_only"


def test_normalization_reconstructs_punctuated_text() -> None:
    text = "नमस्ते नम ।"
    norm = normalize_for_alignment(text, vocab=VOCAB, unk_token_id=3)
    assert " ".join(w.original_word for w in norm.words) == text
    assert norm.words[-1].status == "punctuation_only"


# ---------------------------------------------------------------------------
# Audio loading: explicit AudioLoadError instead of silent fallback
# ---------------------------------------------------------------------------


def test_load_audio_stereo_resamples_and_rejects_bad_files(tmp_path: Path) -> None:
    sr_in = 44_100
    t = np.linspace(0, 0.5, int(sr_in * 0.5), endpoint=False, dtype=np.float32)
    stereo = np.stack([np.sin(2 * np.pi * 220 * t), np.sin(2 * np.pi * 440 * t)], axis=1)
    p_stereo = tmp_path / "stereo.wav"
    sf.write(str(p_stereo), stereo, sr_in)

    audio = load_audio(p_stereo, target_sr=16_000)
    assert audio.ndim == 1
    assert abs(audio.shape[0] - 8_000) <= 5

    p_bad = tmp_path / "bad.wav"
    p_bad.write_bytes(b"NOT_A_WAV_FILE")
    with pytest.raises(AudioLoadError):
        load_audio(p_bad, 16_000)

    p_empty = tmp_path / "empty.wav"
    sf.write(str(p_empty), np.zeros((0,), dtype=np.float32), 16_000)
    with pytest.raises(AudioLoadError):
        load_audio(p_empty, 16_000)

    with pytest.raises(AudioLoadError):
        load_audio(tmp_path / "missing.wav", 16_000)


# ---------------------------------------------------------------------------
# Alignment geometry (model-free, injected emission)
# ---------------------------------------------------------------------------


def test_default_geometry_is_char_boundaries_and_stride_frames() -> None:
    aligner = VakyanshAligner()
    assert aligner.boundary_mode == "char"
    assert aligner._edge_mode == "none"  # no artificial leading/trailing "|"
    assert aligner._frame_map_mode == "stride"
    assert aligner.frame_stride_sec == 0.02


def test_all_boundary_modes_construct() -> None:
    for mode in ("char", "char_vad", "endsep", "endmid", "sep", "mid",
                 "final_vad", "final_posterior"):
        assert VakyanshAligner(boundary_mode=mode) is not None  # type: ignore[arg-type]


def test_oov_word_does_not_leak_into_neighbour_span() -> None:
    # blank x5, "नम" x5, blank x5, "|", omitted-OOV acoustic region x19,
    # "मन" x5, blank x5.
    frames = [0] * 5 + [39, 39, 44, 44, 44] + [0] * 5 + [4] + [0] * 19 + [44, 44, 39, 39, 39] + [0] * 5
    lp = _emission(frames)
    norm = normalize_for_alignment("नम 2024 मन", vocab=VOCAB, unk_token_id=3)

    aligner = VakyanshAligner(blank_id=0, boundary_mode="char")
    aligner._frame_stride_sec = 0.02
    words, _ = aligner._align_supported_words(
        emission=lp,
        supported_words=norm.supported_words,
        oov_indices_set={w.original_index for w in norm.oov_words},
        total_original_words=norm.total_words,
        vocab=VOCAB,
        blank_id=0,
        frame_sec=0.02,
        audio_duration=len(frames) * 0.02,
        audio=torch.zeros(len(frames) * 320, dtype=torch.float32),
    )

    assert [w.word for w in words] == ["नम", "मन"]
    assert math.isclose(words[0].start, 0.10, abs_tol=1e-4)
    assert math.isclose(words[0].end, 0.20, abs_tol=1e-4)  # not stretched to the separator
    assert math.isclose(words[1].start, 0.70, abs_tol=1e-4)


# ---------------------------------------------------------------------------
# CLI glue: punctuated tokens, 3-decimal timings, honest failure flag
# ---------------------------------------------------------------------------


class _DummyAligner:
    """Minimal stand-in so the CLI contract can be tested without a model."""

    def __init__(self, status: str = "ok") -> None:
        self.status = status
        self.last_align_used_fallback = status == "failed"
        self.seen_text = ""

    def load(self, device: str) -> None:  # pragma: no cover - not used
        pass

    def align(self, wav_path: Path, transcript: Transcript) -> Alignment:
        self.seen_text = transcript.text
        if self.status == "failed":
            return Alignment(0.0, 0.0, [], status="failed", reason="all_words_oov")
        words = [
            WordSpan(word=w, start=0.1 * i, end=0.1 * i + 0.05, original_index=i)
            for i, w in enumerate(transcript.text.split())
        ]
        return Alignment(words[0].start, words[-1].end, words, status=self.status)


def test_align_pair_keeps_punctuation_and_uses_millisecond_precision(tmp_path: Path) -> None:
    wav = tmp_path / "clip.wav"
    sf.write(str(wav), np.zeros(24_000, dtype=np.float32), 24_000)

    aligner = _DummyAligner()
    rec = align_pair(aligner, wav, "नमस्ते, आप कैसे हैं?")

    assert aligner.seen_text == "नमस्ते, आप कैसे हैं?"  # punctuation preserved
    assert " ".join(w["w"] for w in rec["hi_words"]) == "नमस्ते, आप कैसे हैं?"
    assert rec["align_status"] == "ok"
    assert rec["align_fallback"] is False
    assert all(len(str(w["start"]).split(".")[-1]) <= 3 for w in rec["hi_words"])


def test_align_pair_flags_failed_alignment(tmp_path: Path) -> None:
    wav = tmp_path / "clip.wav"
    sf.write(str(wav), np.zeros(24_000, dtype=np.float32), 24_000)

    rec = align_pair(_DummyAligner(status="failed"), wav, "नमस्ते")

    assert rec["align_fallback"] is True
    assert rec["align_status"] == "failed"
    assert rec["hi_words"] == []


# ---------------------------------------------------------------------------
# Real checkpoint (skipped when the local model is absent)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def vakyansh_aligner() -> VakyanshAligner:
    if not MODEL_DIR.is_dir():
        pytest.skip(f"{MODEL_DIR} not downloaded")
    aligner = VakyanshAligner()
    aligner.load("cpu")
    return aligner


def test_real_checkpoint_calibrates_blank_and_geometry(vakyansh_aligner: VakyanshAligner) -> None:
    assert vakyansh_aligner.blank_id == 0
    assert vakyansh_aligner.calibration is not None
    assert vakyansh_aligner.calibration.margin_logprob > 0.5
    assert math.isclose(vakyansh_aligner.frame_stride_sec, 0.02, abs_tol=1e-9)


def test_real_checkpoint_never_invents_timeline(vakyansh_aligner: VakyanshAligner, tmp_path: Path) -> None:
    wav = tmp_path / "tone.wav"
    sr = 16_000
    t = np.arange(sr, dtype=np.float32) / sr
    sf.write(str(wav), 0.1 * np.sin(2 * np.pi * 180 * t), sr)

    empty = vakyansh_aligner.align(wav, Transcript(text="   "))
    assert empty.status == "failed" and empty.words == []
    assert empty.reason == "empty_transcript"

    oov = vakyansh_aligner.align(wav, Transcript(text="hello world 2024 test"))
    assert oov.status == "failed" and oov.words == []
    assert oov.reason == "all_words_oov"
    assert vakyansh_aligner.last_align_used_fallback is True

    # A corrupted/missing file is a load error, not a fabricated timeline.
    missing = vakyansh_aligner.align(tmp_path / "missing.wav", Transcript(text="नमस्ते"))
    assert missing.status == "failed"
    assert missing.reason is not None and missing.reason.startswith("audio_load_error")
    assert json.dumps(missing.reason, ensure_ascii=False)
