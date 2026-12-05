from __future__ import annotations

import logging
from pathlib import Path

import torch
import torchaudio.functional as F
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor  # type: ignore[import-untyped]

from src.aligner.base import AlignerModel
from src.preprocessing import load_audio
from src.schema import Alignment, Transcript, WordSpan

log = logging.getLogger(__name__)

_ALIGNER_SR = 16_000


class VakyanshAligner(AlignerModel):
    """CTC forced alignment using the Vakyansh Hindi Wav2Vec2 model
    and torchaudio.functional.forced_align."""

    def __init__(
        self,
        model_id: str = "Harveenchadha/vakyansh-wav2vec2-hindi-him-4200",
    ) -> None:
        self._model_id = model_id
        self._processor: Wav2Vec2Processor | None = None
        self._model: Wav2Vec2ForCTC | None = None
        self._device = "cpu"
        # True when the last align() call could not use the CTC trellis and
        # returned the uniform timeline instead. Surfaced by src/align_cli.py
        # so an audit run can reject silently degraded alignments.
        self.last_align_used_fallback = False

    def load(self, device: str) -> None:
        self._device = device

        repo_models = Path(__file__).resolve().parents[2] / "models" / "vakyansh-wav2vec2-hindi-him-4200"
        local_candidate = Path(self._model_id)
        if local_candidate.is_dir():
            model_path = str(local_candidate.resolve())
            local_only = True
        elif Path("models/vakyansh-wav2vec2-hindi-him-4200").is_dir():
            model_path = str(Path("models/vakyansh-wav2vec2-hindi-him-4200").resolve())
            local_only = True
        elif repo_models.is_dir():
            # Repo-relative fallback so the installed console script works from
            # any working directory on the evaluation host.
            model_path = str(repo_models)
            local_only = True
        else:
            model_path = self._model_id
            local_only = False

        self._processor = Wav2Vec2Processor.from_pretrained(model_path, local_files_only=local_only)
        self._model = Wav2Vec2ForCTC.from_pretrained(model_path, local_files_only=local_only).to(device)
        self._model.eval()

    def align(self, wav_path: Path, transcript: Transcript) -> Alignment:
        if self._model is None or self._processor is None:
            raise RuntimeError("Model not loaded — call load() first")

        self.last_align_used_fallback = False
        audio = load_audio(wav_path, _ALIGNER_SR)
        emission = self._get_emission(audio)
        audio_duration = audio.shape[0] / _ALIGNER_SR
        ratio = audio_duration / emission.shape[1]

        vocab = self._processor.tokenizer.get_vocab()
        inv_vocab = {v: k for k, v in vocab.items()}
        blank_id = self._processor.tokenizer.pad_token_id

        words_text = transcript.text.split()
        if not words_text:
            return Alignment(start=0.0, end=round(audio_duration, 2), words=[])

        try:
            words = self._align_words(
                emission, words_text, inv_vocab, blank_id, ratio,
            )
            if (not words or len(words) != len(words_text)) and words_text:
                log.warning("Forced alignment word count (%d) mismatch text words (%d); falling back to uniform timeline", len(words), len(words_text))
                words = self._fallback_align(words_text, audio_duration)
                self.last_align_used_fallback = True
        except Exception as exc:
            log.warning("Forced alignment encountered error: %s; falling back to uniform timeline", exc)
            words = self._fallback_align(words_text, audio_duration)
            self.last_align_used_fallback = True

        start = words[0].start if words else 0.0
        end = words[-1].end if words else round(audio_duration, 2)

        return Alignment(start=start, end=end, words=words)

    def _get_emission(self, audio: torch.Tensor) -> torch.Tensor:
        """Return log-softmax emission of shape (1, T, C)."""
        assert self._processor is not None and self._model is not None
        inputs = self._processor(
            audio.numpy(), sampling_rate=_ALIGNER_SR, return_tensors="pt",
        )
        input_values = inputs.input_values.to(self._device)
        with torch.inference_mode():
            logits = self._model(input_values).logits
        return torch.nn.functional.log_softmax(logits, dim=-1)

    def _align_words(
        self,
        emission: torch.Tensor,
        words: list[str],
        inv_vocab: dict[int, str],
        blank_id: int,
        ratio: float,
    ) -> list[WordSpan]:
        """Align each word individually against the full emission."""
        assert self._processor is not None

        separator = "|"
        full_text = " ".join(words)
        token_ids = self._tokenize_text(full_text)
        if not token_ids:
            return []

        # Put a word gap before the first word and after the last one. Without
        # them, leading/trailing silence has nowhere to go but the edge words, so
        # the first word was pinned to 0.00 s and the last to the clip end.
        sep_id = self._processor.tokenizer.get_vocab().get(separator)
        if sep_id is not None:
            token_ids = [sep_id] + token_ids + [sep_id]

        targets = torch.tensor([token_ids], dtype=torch.int32, device=self._device)
        input_lengths = torch.tensor([emission.shape[1]], dtype=torch.int32, device=self._device)
        target_lengths = torch.tensor([len(token_ids)], dtype=torch.int32, device=self._device)

        aligned_tokens, scores = F.forced_align(
            emission, targets,
            input_lengths=input_lengths,
            target_lengths=target_lengths,
            blank=blank_id,
        )

        token_spans = F.merge_tokens(aligned_tokens[0], scores[0], blank=blank_id)

        result: list[WordSpan] = []
        word_idx = 0
        current_chars: list[str] = []
        start_frame: int | None = None
        end_frame: int = 0

        for span in token_spans:
            char = inv_vocab.get(span.token, "")
            if char == separator:
                if current_chars and start_frame is not None:
                    target_w = words[word_idx] if word_idx < len(words) else "".join(current_chars)
                    result.append(WordSpan(
                        word=target_w,
                        start=round(start_frame * ratio, 2),
                        end=round(end_frame * ratio, 2),
                    ))
                    word_idx += 1
                    current_chars = []
                    start_frame = None
            else:
                if start_frame is None:
                    start_frame = span.start
                end_frame = span.end
                current_chars.append(char)

        if current_chars and start_frame is not None:
            target_w = words[word_idx] if word_idx < len(words) else "".join(current_chars)
            result.append(WordSpan(
                word=target_w,
                start=round(start_frame * ratio, 2),
                end=round(end_frame * ratio, 2),
            ))

        return result

    def _fallback_align(self, words: list[str], duration: float) -> list[WordSpan]:
        """Uniform fallback timestamps across duration when CTC alignment is unavailable."""
        if not words:
            return []
        step = duration / len(words)
        return [
            WordSpan(
                word=w,
                start=round(i * step, 2),
                end=round((i + 1) * step, 2),
            )
            for i, w in enumerate(words)
        ]

    def _tokenize_text(self, text: str) -> list[int]:
        """Convert text to token IDs using the processor's vocab, character by character."""
        assert self._processor is not None
        ids = self._processor.tokenizer(text, add_special_tokens=False)["input_ids"]
        return [int(i) for i in ids]
