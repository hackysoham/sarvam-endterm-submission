"""ASR abstract interface for audio transcription verification."""
from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np


class ASR(ABC):
    """Abstract interface for speech-to-text models."""

    name: str = "base"
    model_name: str = ""

    @abstractmethod
    def transcribe(self, audio: np.ndarray, sr: int = 24000) -> str:
        """Transcribe audio into text. Returns verbatim string."""
        ...
