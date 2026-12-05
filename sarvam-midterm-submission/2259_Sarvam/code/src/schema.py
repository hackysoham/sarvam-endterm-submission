from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from pydantic import BaseModel, Field


@dataclass
class Transcript:
    """Raw ASR output: full verbatim text for the clip."""

    text: str


@dataclass
class WordSpan:
    word: str
    start: float
    end: float


@dataclass
class Alignment:
    """Forced-alignment output with speech boundaries and word timestamps."""

    start: float
    end: float
    words: list[WordSpan]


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
