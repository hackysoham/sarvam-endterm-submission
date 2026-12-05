"""Synthesizer abstract interface for voice cloning models."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any
import numpy as np


class Synthesizer(ABC):
    """Abstract interface for voice-cloning text-to-speech synthesizers."""

    name: str = "base"
    model_name: str = ""

    @abstractmethod
    def synthesize(self, text: str, ref_wav: str, ref_text: str, seed: int = 0) -> np.ndarray:
        """Synthesize Hindi speech matching the reference voice. Returns float32 array at 24 kHz."""
        ...

    def info(self) -> dict[str, Any]:
        """Metadata describing the synthesizer for attempt logs and manifest pipeline records."""
        return {"name": self.name, "model": self.model_name}
