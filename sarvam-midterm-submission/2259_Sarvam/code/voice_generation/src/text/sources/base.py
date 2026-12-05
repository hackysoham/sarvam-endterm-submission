"""Abstract interface for sentence sources and the Sentence dataclass."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterator

VALID_CATEGORIES = (
    "organisation",
    "place",
    "amount",
    "digits",
    "datetime",
    "product",
    "person",
    "negation",
    "condition",
    "correction",
    "codemix",
    "long",
    "plain",
)


@dataclass
class Sentence:
    """A single sentence with its metadata and survival key spans."""

    id: str
    text: str
    keys: list[str] = field(default_factory=list)
    category: str = "plain"
    corpus: str = "file"


class TextSource(ABC):
    """Abstract interface for text sources yielding Sentence objects."""

    @abstractmethod
    def sentences(self) -> Iterator[Sentence]:
        """Yield Sentence items."""
        ...
