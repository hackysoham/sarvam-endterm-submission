"""Name-to-class registries for Text Sources, TTS Synthesizers, and ASR models."""
from __future__ import annotations

from typing import Type
from .text.sources.base import TextSource
from .tts.base import Synthesizer
from .asr.base import ASR

_TEXT_SOURCES: dict[str, Type[TextSource]] = {}
_TTS_MODELS: dict[str, Type[Synthesizer]] = {}
_ASR_MODELS: dict[str, Type[ASR]] = {}


def register_text_source(name: str, cls: Type[TextSource]) -> None:
    _TEXT_SOURCES[name.lower()] = cls


def get_text_source(name: str) -> Type[TextSource]:
    key = name.lower()
    if key not in _TEXT_SOURCES:
        if key == "file":
            from .text.sources.file import FileTextSource
            register_text_source("file", FileTextSource)
        else:
            raise KeyError(f"Unknown text source: '{name}'. Available: {list(_TEXT_SOURCES.keys())}")
    return _TEXT_SOURCES[key]


def register_tts(name: str, cls: Type[Synthesizer]) -> None:
    _TTS_MODELS[name.lower()] = cls


def get_tts(name: str) -> Type[Synthesizer]:
    key = name.lower()
    if key not in _TTS_MODELS:
        if key == "omnivoice":
            from .tts.omnivoice import OmniVoiceSynthesizer
            register_tts("omnivoice", OmniVoiceSynthesizer)
        else:
            raise KeyError(f"Unknown TTS synthesizer: '{name}'. Available: {list(_TTS_MODELS.keys())}")
    return _TTS_MODELS[key]


def register_asr(name: str, cls: Type[ASR]) -> None:
    _ASR_MODELS[name.lower()] = cls


def get_asr(name: str) -> Type[ASR]:
    key = name.lower()
    if key not in _ASR_MODELS:
        if key == "whisper":
            from .asr.whisper import WhisperASR
            register_asr("whisper", WhisperASR)
        else:
            raise KeyError(f"Unknown ASR model: '{name}'. Available: {list(_ASR_MODELS.keys())}")
    return _ASR_MODELS[key]


# Pre-register built-in file source
from .text.sources.file import FileTextSource
register_text_source("file", FileTextSource)
