"""Deterministic critical-token tags for the English text stream.

``LOSS_SPEC.md`` asks for capped critical-token weighting of the text loss:

    w_t = min(w_max, 1 + beta_E*e_t + beta_N*n_t + beta_C*c_t)
    L_text = sum(m_t * w_t * CE_t) / sum(m_t * w_t)

Tags are only taken from what can be verified without a model: an exact,
case-insensitive lexicon match on the *reference* English target word (the
text the model is trained to say). Nothing is guessed from audio or from model
output, so no tag is "uncertain".

* ``n`` (numbers/amounts/dates): any word containing a digit, number words
  (including lakh/crore), currency/percent units, ordinals, months, weekdays.
* ``c`` (critical semantics): negation, modality, conditions and
  self-correction markers.
* ``e`` (named entities): only from a precomputed tag file
  (``entity_tags_file``, cluster/tag_entities.py): spaCy ``en_core_web_lg`` names
  and places on the *reference* English, with exactly the labels the evaluation's
  E1/E2 entity metrics use. Approved by the team for v8 (2026-11-30); without the
  file ``beta_entity`` must stay 0.

Only the SentencePiece pieces of a tagged word are weighted; PAD/EPAD frames
and untagged words keep weight 1 (times the existing PAD weight).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import torch
from torch import Tensor

TAG_NUMBER = 1
TAG_CRITICAL = 2
TAG_ENTITY = 4

_NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty",
    "sixty", "seventy", "eighty", "ninety", "hundred", "hundreds", "thousand",
    "thousands", "lakh", "lakhs", "lac", "lacs", "crore", "crores", "million",
    "millions", "billion", "billions", "half", "quarter", "dozen", "double",
    "triple", "point", "percent", "per", "cent", "rupee", "rupees", "rs", "inr",
    "paisa", "paise", "dollar", "dollars", "usd", "first", "second", "third",
    "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh",
    "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth",
    "eighteenth", "nineteenth", "twentieth", "thirtieth", "hundredth", "thousandth",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "monday", "tuesday",
    "wednesday", "thursday", "friday", "saturday", "sunday", "pm",
}
# Very frequent words that are rarely the meaning-bearing part ("oh", "am",
# "have", "mean") are deliberately excluded so weighting stays targeted.
# "may" is both a month and a modal; it is tagged in both sets, which is harmless
# (a word gets at most one weight, capped at w_max).
_CRITICAL_WORDS = {
    # negation
    "not", "no", "never", "nothing", "none", "nobody", "nowhere", "neither", "nor",
    "without", "cannot", "can't", "cant", "don't", "dont", "doesn't", "doesnt",
    "didn't", "didnt", "won't", "wont", "isn't", "isnt", "aren't", "arent",
    "wasn't", "wasnt", "weren't", "werent", "haven't", "havent", "hasn't", "hasnt",
    "hadn't", "hadnt", "shouldn't", "shouldnt", "wouldn't", "wouldnt", "couldn't",
    "couldnt", "mustn't", "mustnt", "needn't", "neednt", "refuse", "refused",
    "deny", "denied", "cancel", "cancelled", "canceled",
    # modality
    "must", "can", "could", "may", "might", "should", "would", "will", "shall",
    "need", "needs", "allowed", "possible",
    "required", "mandatory", "optional",
    # conditions
    "if", "unless", "otherwise", "until", "only", "except", "provided", "whether",
    "else", "or",
    # self-correction / replacement
    "sorry", "actually", "rather", "instead", "correction", "wrong",
}
_PUNCT = re.compile(r"^[^\w']+|[^\w']+$")


def normalise_word(word: str) -> str:
    return _PUNCT.sub("", word.strip().lower().replace("’", "'"))


def word_tags(word: str) -> int:
    """Bitmask of TAG_NUMBER / TAG_CRITICAL for one reference target word."""
    token = normalise_word(word)
    if not token:
        return 0
    tags = 0
    if any(char.isdigit() for char in token) or token in _NUMBER_WORDS:
        tags |= TAG_NUMBER
    if token in _CRITICAL_WORDS or token.endswith("n't"):
        tags |= TAG_CRITICAL
    # Hyphenated numbers ("twenty-five", "1.5-lakh").
    if "-" in token and any(part in _NUMBER_WORDS for part in token.split("-")):
        tags |= TAG_NUMBER
    return tags


@dataclass(frozen=True)
class CriticalWeighting:
    enabled: bool = False
    w_max: float = 2.0
    beta_number: float = 1.0
    beta_critical: float = 1.0
    beta_entity: float = 0.0

    def weight_for(self, tags: int) -> float:
        raw = 1.0
        raw += self.beta_number * bool(tags & TAG_NUMBER)
        raw += self.beta_critical * bool(tags & TAG_CRITICAL)
        raw += self.beta_entity * bool(tags & TAG_ENTITY)
        return min(self.w_max, raw)


def weighting_from_config(loss_config: Mapping[str, Any] | None) -> CriticalWeighting:
    section = dict((loss_config or {}).get("critical_token_weighting") or {})
    weighting = CriticalWeighting(
        enabled=bool(section.get("enabled", False)),
        w_max=float(section.get("w_max", 2.0)),
        beta_number=float(section.get("beta_number", 1.0)),
        beta_critical=float(section.get("beta_critical", 1.0)),
        beta_entity=float(section.get("beta_entity", 0.0)),
    )
    if weighting.w_max < 1.0:
        raise ValueError("loss.critical_token_weighting.w_max must be >= 1")
    if min(weighting.beta_number, weighting.beta_critical, weighting.beta_entity) < 0:
        raise ValueError("loss.critical_token_weighting betas must be >= 0")
    if weighting.beta_entity > 0 and not section.get("entity_tags_file"):
        raise ValueError(
            "beta_entity > 0 needs loss.critical_token_weighting.entity_tags_file "
            "(cluster/tag_entities.py output); no guessed spans"
        )
    return weighting


def load_entity_tags(path: str | None) -> dict[str, dict[int, str]]:
    """pair_id -> {word index in the target words: normalised word} (empty without a file)."""
    if not path:
        return {}
    import json
    from pathlib import Path

    raw = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    return {pid: {int(i): str(w) for i, w in words} for pid, words in raw["pairs"].items()}


def frame_tags(
    aligned_words: Iterable[Any], total_frames: int, entity_words: Mapping[int, str] | None = None
) -> Tensor:
    """[T] int tensor: tag bitmask at the frames holding each word's pieces.

    ``entity_words`` (index -> normalised word) marks entity words; the word text must
    match, so a misaligned index is never tagged."""
    tags = torch.zeros(int(total_frames), dtype=torch.long)
    for index, word in enumerate(aligned_words):
        mask = word_tags(word.text)
        if entity_words and entity_words.get(index) == normalise_word(word.text) and entity_words.get(index):
            mask |= TAG_ENTITY
        if not mask:
            continue
        start = int(word.frame_start)
        end = min(int(total_frames), start + len(word.piece_ids))
        if start < end:
            tags[start:end] = mask
    return tags


def frame_weights(tags: Tensor, weighting: CriticalWeighting) -> Tensor:
    """[T] float weights from frame tags (all ones when weighting is off)."""
    weights = torch.ones(tags.shape, dtype=torch.float32)
    if not weighting.enabled:
        return weights
    for mask in torch.unique(tags).tolist():
        if mask:
            weights[tags == mask] = weighting.weight_for(int(mask))
    return weights


def pad_to(values: Sequence[Tensor], length: int, fill: float | int) -> Tensor:
    batch = torch.full((len(values), length), fill, dtype=values[0].dtype)
    for index, value in enumerate(values):
        batch[index, : value.shape[0]] = value
    return batch
