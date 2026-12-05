from __future__ import annotations

from abc import ABC, abstractmethod

from src.t2t.schema import T2TResult


class T2TModel(ABC):
    """Abstract base class for Hindi-to-English translation pipelines."""

    @abstractmethod
    def load(self, device: str) -> None:
        """Load underlying translation, alignment, or scoring models."""
        ...

    @abstractmethod
    def translate(self, hi_text: str) -> T2TResult:
        """Translate Hindi text to monotonic English with candidate generation."""
        ...

    def translate_many(self, hi_texts: list[str]) -> list[T2TResult]:
        """Translate several texts. Subclasses override this to batch work."""
        return [self.translate(t) for t in hi_texts]
