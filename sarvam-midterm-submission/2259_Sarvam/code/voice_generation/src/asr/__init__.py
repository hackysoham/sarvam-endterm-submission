"""Automatic Speech Recognition (ASR) interfaces and model implementations."""
from .base import ASR
from .whisper import WhisperASR

__all__ = ["ASR", "WhisperASR"]
