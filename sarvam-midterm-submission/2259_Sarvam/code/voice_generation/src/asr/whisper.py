"""Whisper ASR implementation using Hugging Face transformers pipeline."""
from __future__ import annotations

import sys
from typing import Any, Sequence
import numpy as np

from .base import ASR


class WhisperASR(ASR):
    """ASR transcription verification using Whisper large-v3."""

    name = "whisper"

    def __init__(
        self,
        model_name: str = "openai/whisper-large-v3",
        language: str = "hindi",
        device: str | None = None,
    ):
        import torch
        from transformers import pipeline

        self.model_name = model_name
        self.language = language

        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        is_cuda = (
            "cuda" in str(self.device)
            or isinstance(self.device, int)
            or (hasattr(torch, "device") and isinstance(self.device, torch.device) and self.device.type == "cuda")
        )
        torch_dtype = torch.float16 if is_cuda else torch.float32

        # Hardware optimizations for Ampere / Ada Lovelace / Hopper (L4, A100, RTX 4090)
        if torch.cuda.is_available() and is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            # Off: autotuning per input length is slow and makes results differ between processes.
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

        model_kwargs: dict[str, Any] = {}
        if is_cuda:
            model_kwargs["attn_implementation"] = "sdpa"

        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model_name,
            device=self.device,
            torch_dtype=torch_dtype,
            model_kwargs=model_kwargs,
        )

    def _generate_kwargs(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "task": "transcribe",
            "temperature": 0.0,
            "no_repeat_ngram_size": 4,
            "max_new_tokens": 440,
            # Hugging Face name; "condition_on_previous_text" (openai-whisper's name) is rejected
            # by transformers 5.x, which made every transcription fail silently.
            "condition_on_prev_tokens": False,
            # No compression_ratio_threshold: with a single temperature there is no fallback, so
            # transformers ignores it (verified on GPU). logprob/no_speech still skip empty audio.
            "logprob_threshold": -1.0,
            "no_speech_threshold": 0.6,
        }

    @staticmethod
    def _prepare(audio: np.ndarray | None, sr: int) -> dict[str, Any] | None:
        """Pipeline input for one clip, or None if it is empty, non-finite, ultra-short or near-silent
        (those can crash the Whisper feature extractor and are transcribed as "")."""
        if audio is None or len(audio) == 0:
            return None
        af = np.asarray(audio, dtype=np.float32)
        if not np.isfinite(af).all():
            return None
        if af.ndim > 1:
            af = af.mean(axis=1)
        if len(af) < int(sr * 0.1) or np.max(np.abs(af)) < 1e-5:
            return None
        return {"raw": af, "sampling_rate": sr}

    @staticmethod
    def _text(result: Any) -> str:
        return str(result.get("text", "") if isinstance(result, dict) else result).strip()

    @staticmethod
    def _is_long(inp: dict[str, Any]) -> bool:
        """Over 30 s: Whisper switches to long-form decoding, which requires timestamps."""
        return len(inp["raw"]) > 30 * inp["sampling_rate"]

    _warned = False

    def _warn(self, err: Exception) -> None:
        """Report the first transcription error instead of hiding it behind an empty transcript."""
        if not WhisperASR._warned:
            WhisperASR._warned = True
            print(f"[WhisperASR] transcription failed, returning empty text: {type(err).__name__}: {err}",
                  file=sys.stderr)

    def _run_one(self, inp: dict[str, Any], generate_kwargs: dict[str, Any]) -> str:
        import torch

        kw = dict(generate_kwargs, return_timestamps=True) if self._is_long(inp) else generate_kwargs
        with torch.inference_mode():
            # The pipeline pops keys from its input dict, so pass a copy (keeps retries working).
            return self._text(self.pipe(dict(inp), generate_kwargs=kw))

    def transcribe(self, audio: np.ndarray, sr: int = 24000) -> str:
        import torch

        input_data = self._prepare(audio, sr)
        if input_data is None:
            return ""
        generate_kwargs = self._generate_kwargs()

        try:
            return self._run_one(input_data, generate_kwargs)
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            try:
                return self._run_one(input_data, generate_kwargs)
            except Exception as e:
                self._warn(e)
                return ""
        except Exception as e:
            self._warn(e)
            return ""

    def transcribe_batch(
        self,
        audios: Sequence[np.ndarray],
        sr: int = 24000,
        batch_size: int = 8,
    ) -> list[str]:
        """Transcribe multiple audio clips in parallel with batched GPU forward passes."""
        import torch

        if not audios:
            return []

        out = [""] * len(audios)
        prepared = [(idx, self._prepare(a, sr)) for idx, a in enumerate(audios)]
        prepared = [(idx, inp) for idx, inp in prepared if inp is not None]
        if not prepared:
            return out
        generate_kwargs = self._generate_kwargs()

        # Clips over 30 s need long-form decoding, so they go one at a time.
        for idx, inp in prepared:
            if self._is_long(inp):
                out[idx] = self.transcribe(inp["raw"], sr)
        prepared = [(idx, inp) for idx, inp in prepared if not self._is_long(inp)]
        if not prepared:
            return out
        valid_indices = [idx for idx, _ in prepared]
        inputs = [inp for _, inp in prepared]

        try:
            with torch.inference_mode():
                results = self.pipe([dict(i) for i in inputs], batch_size=batch_size, generate_kwargs=generate_kwargs)
            for orig_idx, r in zip(valid_indices, results):
                out[orig_idx] = self._text(r)
        except Exception as e:
            # On batch failure (OOM or otherwise), fall back to item-by-item processing
            if isinstance(e, torch.cuda.OutOfMemoryError) and torch.cuda.is_available():
                torch.cuda.empty_cache()
            for orig_idx, inp in zip(valid_indices, inputs):
                try:
                    out[orig_idx] = self._run_one(inp, generate_kwargs)
                except Exception as e2:
                    self._warn(e2)
                    out[orig_idx] = ""

        return out
