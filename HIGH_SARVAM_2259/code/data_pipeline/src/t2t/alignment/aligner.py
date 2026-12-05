from __future__ import annotations

import logging
import string
from typing import Optional

import torch
from simalign import SentenceAligner

log = logging.getLogger(__name__)

_PUNCT = string.punctuation + "।॥“”‘’…"


def tokenize(text: str) -> list[str]:
    """Split on whitespace and strip punctuation from the edges.

    No \\w regexes: Python's \\w can break Devanagari words at vowel signs (matras).
    """
    toks = [t.strip(_PUNCT) for t in text.split()]
    return [t for t in toks if t]


class CrossLingualWordAligner:
    """Sentence aligner: links Hindi words to English words (SimAlign, itermax).

    ONE instance is shared by the LLM-2 alignment hint and by the candidate scorer
    (average lag / normalised tau), so LLM-2 is guided and judged by the same
    alignment. It is also the only SimAlign model loaded, which keeps VRAM low.
    """

    def __init__(
        self,
        model: str = "bert",
        token_type: str = "bpe",
        matching_methods: str = "i",
        device: Optional[str] = None,
    ) -> None:
        self.model = model
        self.token_type = token_type
        self.matching_methods = matching_methods
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._aligner: SentenceAligner | None = None

    def load(self, device: Optional[str] = None) -> None:
        if device:
            self.device = device
        if self._aligner is None:
            log.info("Loading SimAlign (%s) on %s...", self.model, self.device)
            self._aligner = SentenceAligner(
                model=self.model,
                token_type=self.token_type,
                matching_methods=self.matching_methods,
                device=self.device,
            )

    def get_links(self, hi_txt: str, en_txt: str) -> tuple[list[str], list[str], list[tuple[int, int]]]:
        """The single alignment used everywhere.

        Returns (src_tokens, tgt_tokens, links); links are sorted (src_idx, tgt_idx).
        English is aligned lowercased (stable) but tgt_tokens keep their original case.
        """
        src = tokenize(hi_txt or "")
        tgt = tokenize(en_txt or "")
        if not src or not tgt:
            return src, tgt, []

        if self._aligner is None:
            self.load()
        try:
            assert self._aligner is not None
            links = self._aligner.get_word_aligns(src, [t.lower() for t in tgt]).get("itermax", [])
        except Exception as e:
            log.warning("Word alignment failed (%s)", e)
            return src, tgt, []
        return src, tgt, sorted((int(s), int(t)) for s, t in links)

    def alignment_hint(self, hi_txt: str, en_txt: str) -> str:
        """Hindi-ordered list of 'hindi word -> aligned English words' for LLM-2.

        An explicit list of pairs (not a re-ordered sentence) so LLM-2 sees the word
        order without a broken sentence to copy; Hindi words with no English
        counterpart are marked.
        """
        src, tgt, links = self.get_links(hi_txt, en_txt)
        by_src: dict[int, list[int]] = {}
        for s, t in links:
            by_src.setdefault(s, []).append(t)
        lines = []
        for i, w in enumerate(src):
            if i in by_src:
                en = " ".join(tgt[t] for t in sorted(set(by_src[i])))
                lines.append(f"{i + 1}. {w} → {en}")
            else:
                lines.append(f"{i + 1}. {w} → (no direct English word)")
        return "\n".join(lines)

    def align(self, hi_txt: str, en_txt: str) -> str:
        """Alias of alignment_hint (kept for the old `align()` API)."""
        if not hi_txt or not en_txt:
            return en_txt
        return self.alignment_hint(hi_txt, en_txt)


# Convenience function matching the notebook API
_default_aligner: CrossLingualWordAligner | None = None


def align(hi_txt: str, en_txt: str) -> str:
    global _default_aligner
    if _default_aligner is None:
        _default_aligner = CrossLingualWordAligner()
    return _default_aligner.align(hi_txt, en_txt)
