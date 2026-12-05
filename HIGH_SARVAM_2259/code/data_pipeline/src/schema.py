from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

from pydantic import BaseModel, Field


@dataclass
class Transcript:
    """Source transcript for forced alignment.

    ``text`` is kept verbatim (punctuation included). The aligner strips
    punctuation internally for CTC emission scoring but always returns the
    original word tokens, so ``hi_words`` can reconstruct ``hi_text``.
    """

    text: str
    language: str = "hi"
    clip_id: str | None = None


@dataclass
class WordSpan:
    """Aligned word span in seconds."""

    word: str
    start: float
    end: float
    score: float | None = None
    original_index: int | None = None
    status: Literal["ok", "oov", "failed"] = "ok"


@dataclass
class Alignment:
    """Forced-alignment output with speech boundaries and word timestamps."""

    start: float
    end: float
    words: list[WordSpan]
    status: Literal["ok", "partial", "failed"] = "ok"
    method: str = "ctc_vakyansh"
    score: float | None = None
    failed_words: list[int] = field(default_factory=list)
    oov_words: list[int] = field(default_factory=list)
    oov_chars: dict[int, list[str]] = field(default_factory=dict)
    reason: str | None = None
    normalized_text: str | None = None
    total_words: int = 0
    supported_words: int = 0


class SentenceOut(BaseModel):
    """Sentence-level segment with verbatim punctuated Hindi and English translation targets.
    
    Per Section 3 Part A & Section 5.2:
    - hi_text holds the verbatim transcript ending with sentence-final punctuation (। / ? / !).
    """

    hi_text: str
    hi_start: float
    hi_end: float
    en_text: Optional[str] = None
    en_alt: list[str] = Field(default_factory=list)


class WordOut(BaseModel):
    w: str
    start: float
    end: float


class SourceMetadata(BaseModel):
    """Provenance tracking required by Section 5.2 to calculate unique training hours."""

    corpus: str
    source_file: str
    start: float
    end: float
    synthetic: bool = False
    model: Optional[str] = None
    voice: Optional[str] = None


class ClipResult(BaseModel):
    """Complete record specification for Part A dataset per Section 5.2."""

    id: str
    audio: str
    duration: float
    speaker_id: Optional[str] = None
    source: SourceMetadata
    sentences: list[SentenceOut]
    hi_words: list[WordOut]
    translation_method: Optional[str] = "indictrans2"
