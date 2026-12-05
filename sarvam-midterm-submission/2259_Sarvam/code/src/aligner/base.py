from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from src.schema import Alignment, Transcript


class AlignerModel(ABC):
    @abstractmethod
    def load(self, device: str) -> None: ...

    @abstractmethod
    def align(self, wav_path: Path, transcript: Transcript) -> Alignment: ...
