from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Literal

# Zero-width characters that should be stripped for CTC alignment
_ZERO_WIDTH_CHARS = frozenset({"\u200b", "\u200c", "\u200d", "\ufeff"})

# Punctuation characters (ASCII + Devanagari + typographic) stripped from word edges/interior
_PUNCTUATION_CHARS = frozenset(
    {
        ".",
        ",",
        "!",
        "?",
        ";",
        ":",
        '"',
        "'",
        "(",
        ")",
        "[",
        "]",
        "{",
        "}",
        "-",
        "—",
        "–",
        "…",
        "/",
        "\\",
        "|",
        "।",  # Devanagari Danda
        "॥",  # Devanagari Double Danda
        "॰",  # Devanagari Abbreviation Sign
        "“",
        "”",
        "‘",
        "’",
        "«",
        "»",
        "~",
        "@",
        "#",
        "$",
        "%",
        "^",
        "&",
        "*",
        "_",
        "+",
        "=",
        "<",
        ">",
        "`",
    }
)


@dataclass(frozen=True)
class NormalizedWord:
    """Alignment representation of one original transcript word."""

    original_index: int
    original_word: str
    alignment_word: str
    status: Literal["ok", "oov", "punctuation_only"]
    oov_chars: list[str]
    token_ids: list[int]


@dataclass(frozen=True)
class NormalizedTranscript:
    """Three-level transcript representation preserving original words and indices."""

    original_text: str
    normalized_text: str
    words: list[NormalizedWord]

    @property
    def total_words(self) -> int:
        return len(self.words)

    @property
    def spoken_words(self) -> list[NormalizedWord]:
        return [w for w in self.words if w.status != "punctuation_only"]

    @property
    def supported_words(self) -> list[NormalizedWord]:
        return [w for w in self.words if w.status == "ok"]

    @property
    def oov_words(self) -> list[NormalizedWord]:
        return [w for w in self.words if w.status == "oov"]


def _strip_zero_width(text: str) -> str:
    return "".join(ch for ch in text if ch not in _ZERO_WIDTH_CHARS)


def _strip_punctuation(text: str) -> str:
    out: list[str] = []
    for ch in text:
        if ch in _PUNCTUATION_CHARS or unicodedata.category(ch).startswith("P"):
            continue
        out.append(ch)
    return "".join(out)


def normalize_for_alignment(
    transcript_text: str,
    vocab: dict[str, int],
    unk_token_id: int = 3,
) -> NormalizedTranscript:
    """Normalize a transcript for CTC alignment without modifying the original text.

    Steps per whitespace-delimited original word:
      1. Unicode NFC normalization (decomposes precomposed nukta letters such as क़ -> क + ़).
      2. Strip ZWJ / ZWNJ / zero-width characters.
      3. Strip punctuation. If nothing remains, classify as ``punctuation_only`` so it is
         never treated as a spoken word or fed to CTC as ``<unk>``.
      4. Validate every character against ``vocab``. Any character absent from ``vocab``
         (or mapping to ``unk_token_id``) is recorded in ``oov_chars`` and the word is
         marked ``oov`` — never silently aligned as ``<unk>``.
    """
    raw_words = transcript_text.split()
    normalized_words: list[NormalizedWord] = []

    for idx, orig in enumerate(raw_words):
        nfc = unicodedata.normalize("NFC", orig)
        no_zw = _strip_zero_width(nfc)
        cleaned = _strip_punctuation(no_zw)

        if not cleaned:
            normalized_words.append(
                NormalizedWord(
                    original_index=idx,
                    original_word=orig,
                    alignment_word="",
                    status="punctuation_only",
                    oov_chars=[],
                    token_ids=[],
                )
            )
            continue

        oov: list[str] = []
        token_ids: list[int] = []
        for ch in cleaned:
            tid = vocab.get(ch)
            if tid is None or tid == unk_token_id:
                oov.append(ch)
            else:
                token_ids.append(int(tid))

        if oov or not token_ids:
            normalized_words.append(
                NormalizedWord(
                    original_index=idx,
                    original_word=orig,
                    alignment_word=cleaned,
                    status="oov",
                    oov_chars=oov,
                    token_ids=[],
                )
            )
        else:
            normalized_words.append(
                NormalizedWord(
                    original_index=idx,
                    original_word=orig,
                    alignment_word=cleaned,
                    status="ok",
                    oov_chars=[],
                    token_ids=token_ids,
                )
            )

    norm_text = " ".join(w.alignment_word for w in normalized_words if w.status == "ok")
    return NormalizedTranscript(
        original_text=transcript_text,
        normalized_text=norm_text,
        words=normalized_words,
    )
