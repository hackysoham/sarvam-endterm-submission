from __future__ import annotations

import logging
import sys
from pathlib import Path

import soundfile as sf
import torch
import torchaudio

from src.asr.base import ASRModel
from src.preprocessing import is_silence_or_empty, load_audio
from src.schema import Transcript

log = logging.getLogger(__name__)

# Constants for long-form chunking
CHUNK_HARD_MAX = 30.0  # seconds; model collapses past 30s
CHUNK_TARGET = 25.0    # seconds; optimal balance of context and stability
LOOP_REPETITION = 0.5
LOOP_MIN_WORDS = 20


def split_on_silence(
    wav: torch.Tensor,
    sr: int = 16000,
    target: float = CHUNK_TARGET,
    hard_max: float = CHUNK_HARD_MAX,
    win_ms: float = 30.0,
    rel_db: float = 25.0,
    min_sil: float = 0.25,
) -> list[tuple[int, int]]:
    """Cut `wav` into segments <= hard_max seconds, preferring silent boundaries.

    Returns a list of (start_sample, end_sample).
    """
    n = wav.shape[-1]
    if n <= int(hard_max * sr):
        return [(0, n)]

    hop = max(1, int(sr * win_ms / 1000))
    frames = wav[: (n // hop) * hop].reshape(-1, hop)
    rms = frames.pow(2).mean(dim=1).clamp_min(1e-12).sqrt()
    db = 20 * torch.log10(rms)
    thresh = db.max() - rel_db
    quiet = db < thresh  # True where silent

    # contiguous silent runs, in frames
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, q in enumerate(quiet.tolist()):
        if q and start is None:
            start = i
        elif not q and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(quiet)))

    min_frames = int(min_sil * sr / hop)
    # midpoint of each sufficiently long silence, as a sample index
    cuts = [((a + b) // 2) * hop for a, b in runs if (b - a) >= min_frames]

    segs: list[tuple[int, int]] = []
    pos = 0
    while n - pos > int(hard_max * sr):
        lo, hi = pos + int(5.0 * sr), pos + int(hard_max * sr)
        ideal = pos + int(target * sr)
        usable = [c for c in cuts if lo < c < hi]
        cut = min(usable, key=lambda c: abs(c - ideal)) if usable else hi
        segs.append((pos, cut))
        pos = cut
    if pos < n:
        segs.append((pos, n))
    return segs


def _repetition(words: list[str], n: int = 4) -> float:
    """Fraction of n-gram positions that repeat an earlier n-gram."""
    if len(words) < n:
        return 0.0
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return (len(grams) - len(set(grams))) / max(1, len(grams))


def _collapse_repeats(words: list[str], keep: int = 2, max_n: int = 4) -> list[str]:
    """Shorten any run where the same 1..max_n-word phrase repeats back to back."""
    out = list(words)
    for n in range(1, max_n + 1):
        res: list[str] = []
        i = 0
        while i < len(out):
            gram = out[i : i + n]
            j = i + n
            reps = 1
            while len(gram) == n and out[j : j + n] == gram:
                reps += 1
                j += n
            if reps > keep:
                res.extend(gram * keep)
                i = j
            else:
                res.append(out[i])
                i += 1
        out = res
    return out


class IndicTranscribeASR(ASRModel):
    """Adapter for bodhan-ai/indic-transcribe-core with automatic chunking for >30s audio."""

    def __init__(self, model_id: str = "bodhan-ai/indic-transcribe-core", lang: str = "hi") -> None:
        self._model_id = model_id
        self._lang = lang
        self._model: object | None = None
        self._device: str = "cpu"

    def load(self, device: str) -> None:
        self._device = device
        local_candidate = Path(self._model_id)
        project_root = Path(__file__).resolve().parent.parent.parent
        project_model = project_root / "models" / "indic-transcribe-core"

        if local_candidate.is_dir():
            model_dir = str(local_candidate.resolve())
        elif project_model.is_dir():
            model_dir = str(project_model.resolve())
        elif Path("models/indic-transcribe-core").is_dir():
            model_dir = str(Path("models/indic-transcribe-core").resolve())
        else:
            from huggingface_hub import snapshot_download
            model_dir = snapshot_download(self._model_id)

        if model_dir not in sys.path:
            sys.path.insert(0, model_dir)

        from indic_transcribe import IndicTranscribe  # type: ignore[import-untyped]

        self._model = IndicTranscribe.from_pretrained(model_dir, device=device)

    def transcribe(self, wav_path: Path) -> Transcript:
        if self._model is None:
            raise RuntimeError("Model not loaded — call load() first")

        info = sf.info(str(wav_path))
        duration = info.duration

        audio_tensor = load_audio(wav_path, 16000)
        if is_silence_or_empty(audio_tensor, sr=16000):
            log.info("Audio in %s is digital silence or below energy threshold; returning empty transcript", wav_path.name)
            return Transcript(text="")

        with torch.inference_mode():
            if duration <= CHUNK_HARD_MAX:
                log.info("Audio duration is %.2fs (<= %.1fs); transcribing single pass", duration, CHUNK_HARD_MAX)
                text = self._model(str(wav_path), lang=self._lang)
                if isinstance(text, list):
                    text = text[0]
            else:
                log.info("Audio duration is %.2fs (> %.1fs); applying chunking", duration, CHUNK_HARD_MAX)
                text = self._transcribe_chunked(wav_path)

        return Transcript(text=text.strip())

    def _transcribe_chunked(self, wav_path: Path) -> str:
        """Chunk audio clips > 30 seconds into <= 30s segments, transcribe each,
        and concatenate output in the correct order to obtain the final transcript."""
        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        wav = torch.as_tensor(data).mean(dim=1)
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)

        chunks = split_on_silence(wav, sr=16000, target=CHUNK_TARGET, hard_max=CHUNK_HARD_MAX)
        log.info("Split %.2fs audio into %d chunks for sequential ASR", wav.shape[0] / 16000, len(chunks))

        chunk_transcripts: list[str] = []
        for i, (start_sample, end_sample) in enumerate(chunks):
            piece = wav[start_sample:end_sample]
            if piece.numel() < 1600:  # skip segments < 0.1s
                continue
            chunk_text = self._decode_piece(piece)
            if chunk_text and chunk_text.strip():
                log.debug("Chunk %d/%d (%d samples): %s", i + 1, len(chunks), piece.numel(), chunk_text)
                chunk_transcripts.append(chunk_text.strip())

        concatenated_text = " ".join(chunk_transcripts)
        return concatenated_text

    def _decode_piece(self, piece: torch.Tensor, depth: int = 0) -> str:
        """Decode one chunk; if it loops, split it at a pause and decode the halves."""
        text = self._model(piece, lang=self._lang)
        if isinstance(text, list):
            text = text[0]
        words = text.split()
        looped = len(words) >= LOOP_MIN_WORDS and _repetition(words) > LOOP_REPETITION
        if not looped:
            return text

        if depth >= 2 or piece.numel() < 4 * 16000:
            return " ".join(_collapse_repeats(words))

        half = piece.numel() / 16000 / 2
        parts = split_on_silence(piece, target=half, hard_max=half + 2.0)
        if len(parts) < 2:
            m = piece.numel() // 2
            parts = [(0, m), (m, piece.numel())]

        return " ".join(
            t.strip()
            for t in (self._decode_piece(piece[x:y], depth + 1) for x, y in parts if y - x >= 1600)
            if t and t.strip()
        )
