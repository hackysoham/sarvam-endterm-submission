from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence

from src.schema import Alignment, Transcript


class PunctuationModel(ABC):
    """Abstract base class for punctuation restoration models."""

    @abstractmethod
    def punctuate(
        self,
        wav_path: Path | None = None,
        transcript: Transcript | str | None = None,
        alignment: Alignment | None = None,
        text: str | None = None,
    ) -> str:
        """Punctuate an unpunctuated text or ASR transcript.

        Args:
            wav_path: Optional path to the audio file.
            transcript: Transcript object or string.
            alignment: Optional word alignment metadata.
            text: Optional raw text string.

        Returns:
            Properly punctuated text.
        """
        ...

    def punctuate_batch(
        self,
        texts: Sequence[str],
        batch_size: int = 8,
    ) -> list[str]:
        """Punctuate multiple texts in batch."""
        return [self.punctuate(text=t) for t in texts]
