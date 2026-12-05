"""Pack whole-sentence SentencePiece pieces onto timed text-frame positions.

Provenance: Moshi paper §3.4.4, Eq. (5), is the closest published recipe:
SentencePiece pieces are placed from a word's start frame, PAD fills other
in-utterance text positions, and EPAD is placed immediately before a word when
that slot is free. This is a documented engineering adaptation, NOT proven to
be Hibiki-Zero SFT's exact packing rule. In particular, floor quantization is
an explicit configurable assumption because the paper does not specify how to
round off-grid timestamps.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Sequence

from .manifest import WordSpan


class TextAlignmentError(ValueError):
    """Raised when transcript offsets or timed spans cannot be aligned safely."""


class TimestampRounding(str, Enum):
    """Timestamp-to-frame rule; ``FLOOR`` is the documented default assumption."""

    FLOOR = "floor"
    NEAREST = "nearest"
    CEIL = "ceil"


@dataclass(frozen=True)
class TextAlignmentConfig:
    frame_rate: float = 12.5
    rounding: TimestampRounding = TimestampRounding.FLOOR
    pad_token_id: int = 3
    epad_token_id: int = 0
    # Moshi §3.4.4 places EPAD at frame zero and shifts the first word one
    # frame right when its timestamp maps to frame zero.
    shift_first_word_at_zero: bool = True
    # "reject" is the conservative default. "shift_forward" keeps every
    # wordpiece when floor-rounded adjacent words overlap, moving only the
    # affected wordpiece run to the next free frame. It never overwrites a
    # token or edits audio.
    collision_policy: str = "reject"

    def __post_init__(self) -> None:
        if not math.isfinite(self.frame_rate) or self.frame_rate <= 0:
            raise ValueError("frame_rate must be finite and positive")
        if self.pad_token_id < 0 or self.epad_token_id < 0:
            raise ValueError("PAD and EPAD IDs must be non-negative")
        if self.pad_token_id == self.epad_token_id:
            raise ValueError("PAD and EPAD IDs must differ")
        try:
            TimestampRounding(self.rounding)
        except ValueError as exc:
            raise ValueError(f"unsupported timestamp rounding policy: {self.rounding!r}") from exc
        if self.collision_policy not in {"reject", "shift_forward", "frame_placement"}:
            raise ValueError(
                "collision_policy must be 'reject', 'shift_forward' or 'frame_placement'"
            )


@dataclass(frozen=True)
class AlignedWord:
    """One timed word and the SentencePiece IDs assigned to its start frame."""

    text: str
    start: float
    end: float
    frame_start: int
    piece_ids: tuple[int, ...]


@dataclass(frozen=True)
class TextAlignment:
    """Frame-aligned text IDs plus the reversible piece-to-word assignment."""

    token_ids: tuple[int, ...]
    words: tuple[AlignedWord, ...]
    piece_to_word: tuple[int, ...]
    rounding: TimestampRounding
    frame_rate: float


def timestamp_to_frame(
    timestamp_seconds: float,
    *,
    frame_rate: float = 12.5,
    rounding: TimestampRounding = TimestampRounding.FLOOR,
) -> int:
    """Map a non-negative timestamp to a frame using an explicit policy.

    ``floor`` maps an onset to the frame whose left edge precedes it. ``nearest``
    uses half-up ties (not Python's banker's rounding); ``ceil`` maps to the
    first frame at or after the onset.
    """
    if isinstance(timestamp_seconds, bool) or not isinstance(
        timestamp_seconds, (int, float)
    ):
        raise TypeError("timestamp_seconds must be a number")
    timestamp = float(timestamp_seconds)
    if not math.isfinite(timestamp) or timestamp < 0:
        raise ValueError("timestamp_seconds must be finite and non-negative")
    if not math.isfinite(frame_rate) or frame_rate <= 0:
        raise ValueError("frame_rate must be finite and positive")
    policy = TimestampRounding(rounding)
    position = timestamp * frame_rate
    if policy is TimestampRounding.FLOOR:
        return math.floor(position)
    if policy is TimestampRounding.CEIL:
        return math.ceil(position)
    return math.floor(position + 0.5)


def align_sentencepiece_words(
    tokenizer: Any,
    target_text: str,
    word_spans: Sequence[WordSpan],
    num_frames: int,
    *,
    config: TextAlignmentConfig = TextAlignmentConfig(),
    forbidden_token_ids: Iterable[int] = (),
) -> TextAlignment:
    """Encode a whole sentence with immutable-proto offsets and align its pieces.

    Span-to-word mapping is fail-closed: spans must correspond in order to the
    non-whitespace words in ``target_text``. SentencePiece offsets are treated
    as UTF-8 byte offsets, converted to Python character ranges, then matched to
    those words. A piece crossing two timed words or a word with no pieces is
    rejected rather than guessed.
    """
    if not isinstance(target_text, str) or not target_text.strip():
        raise TextAlignmentError("target_text must be a non-empty string")
    if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 1:
        raise ValueError("num_frames must be a positive integer")
    spans = tuple(word_spans)
    if not spans:
        raise TextAlignmentError("word_spans must not be empty")

    lexical_ranges = timed_word_ranges(target_text)
    if len(lexical_ranges) != len(spans):
        raise TextAlignmentError(
            "target_text whitespace-word count does not match timed word-span count "
            f"({len(lexical_ranges)} != {len(spans)})"
        )

    normalized_spans: list[tuple[float, float, str]] = []
    previous_start = -math.inf
    for index, (span, lexical) in enumerate(zip(spans, lexical_ranges)):
        start = _finite_nonnegative(span.start, f"word_spans[{index}].start")
        end = _finite_nonnegative(span.end, f"word_spans[{index}].end")
        if end <= start:
            raise TextAlignmentError(f"word_spans[{index}] must have end > start")
        if start < previous_start:
            raise TextAlignmentError("word_spans must be ordered by nondecreasing start")
        previous_start = start
        lexical_text = lexical[2]
        if span.text is not None and _normalise_word_match(span.text) != _normalise_word_match(lexical_text):
            raise TextAlignmentError(
                f"word_spans[{index}].text {span.text!r} does not match "
                f"target_text word {lexical_text!r}"
            )
        normalized_spans.append((start, end, lexical_text))

    proto = _encode_immutable_proto(tokenizer, target_text)
    proto_pieces = tuple(getattr(proto, "pieces", ()))
    if not proto_pieces:
        raise TextAlignmentError("SentencePiece immutable proto contains no pieces")
    byte_to_char = _utf8_byte_boundaries(target_text)
    forbidden = set(forbidden_token_ids)
    forbidden.update((config.pad_token_id, config.epad_token_id))

    assigned: list[list[int]] = [[] for _ in spans]
    piece_word_ids: list[int] = []
    for piece_index, piece in enumerate(proto_pieces):
        token_id = _piece_field(piece, "id", piece_index, int)
        if token_id < 0:
            raise TextAlignmentError(f"SentencePiece piece {piece_index} has negative ID")
        if token_id in forbidden:
            raise TextAlignmentError(
                f"SentencePiece piece {piece_index} uses reserved token ID {token_id}"
            )
        begin = _piece_field(piece, "begin", piece_index, int)
        end = _piece_field(piece, "end", piece_index, int)
        if begin < 0 or end <= begin:
            raise TextAlignmentError(
                f"SentencePiece piece {piece_index} has invalid byte offsets [{begin}, {end})"
            )
        try:
            char_begin, char_end = byte_to_char[begin], byte_to_char[end]
        except KeyError as exc:
            raise TextAlignmentError(
                f"SentencePiece piece {piece_index} offset is not a UTF-8 character boundary"
            ) from exc

        overlapping_words = [
            index
            for index, (word_begin, word_end, _) in enumerate(lexical_ranges)
            if max(char_begin, word_begin) < min(char_end, word_end)
        ]
        if len(overlapping_words) > 1:
            raise TextAlignmentError(
                f"SentencePiece piece {piece_index} crosses timed word boundaries"
            )
        if overlapping_words:
            word_index = overlapping_words[0]
        else:
            # Whitespace-only pieces are assigned to the next word. Trailing
            # whitespace has no timed word and is rejected rather than dropped.
            next_words = [
                index
                for index, (word_begin, _, _) in enumerate(lexical_ranges)
                if word_begin >= char_end
            ]
            if next_words:
                word_index = next_words[0]
            else:
                # A trailing punctuation-only token still belongs to the
                # previous timed word; it has no independent acoustic span.
                previous_words = [
                    index
                    for index, (_, word_end, _) in enumerate(lexical_ranges)
                    if word_end <= char_begin
                ]
                if not previous_words:
                    raise TextAlignmentError(
                        f"SentencePiece piece {piece_index} has no timed word overlap"
                    )
                word_index = previous_words[-1]
        assigned[word_index].append(token_id)
        piece_word_ids.append(word_index)

    if any(not pieces for pieces in assigned):
        missing = [index for index, pieces in enumerate(assigned) if not pieces]
        raise TextAlignmentError(f"timed word(s) have no SentencePiece IDs: {missing}")

    slots = [config.pad_token_id] * num_frames
    aligned_words: list[AlignedWord] = []
    if config.collision_policy == "frame_placement":
        return _align_with_frame_placement(
            spans, lexical_ranges, assigned, normalized_spans, piece_word_ids,
            num_frames, config,
        )
    for word_index, (span, lexical, piece_ids) in enumerate(
        zip(spans, lexical_ranges, assigned)
    ):
        start, end, text = normalized_spans[word_index]
        frame_start = timestamp_to_frame(
            start, frame_rate=config.frame_rate, rounding=config.rounding
        )
        if frame_start >= num_frames:
            raise TextAlignmentError(
                f"word {text!r} maps to frame {frame_start}, outside {num_frames} target frames"
            )

        token_start = frame_start
        if word_index == 0 and frame_start == 0 and config.shift_first_word_at_zero:
            # Moshi §3.4.4's special first-word case: EPAD occupies frame 0,
            # and the first word's pieces are shifted one frame to the right.
            slots[0] = config.epad_token_id
            token_start = 1
        else:
            epad_frame = frame_start - 1
            if epad_frame >= 0 and slots[epad_frame] == config.pad_token_id:
                slots[epad_frame] = config.epad_token_id

        token_end = token_start + len(piece_ids)
        if token_end > num_frames:
            raise TextAlignmentError(
                f"word {text!r} needs frames [{token_start}, {token_end}), "
                f"past target length {num_frames}"
            )
        occupied = [
            frame
            for frame in range(token_start, token_end)
            if slots[frame] != config.pad_token_id
        ]
        if occupied:
            if config.collision_policy == "reject":
                raise TextAlignmentError(
                    f"wordpiece collision for {text!r} at frame(s) {occupied}"
                )
            shifted_start = _next_free_run(
                slots,
                start=token_start,
                length=len(piece_ids),
                pad_token_id=config.pad_token_id,
            )
            if shifted_start is None:
                raise TextAlignmentError(
                    f"wordpiece collision for {text!r} at frame(s) {occupied} "
                    "and no free frame run remains"
                )
            token_start = shifted_start
            token_end = token_start + len(piece_ids)
        slots[token_start:token_end] = piece_ids
        aligned_words.append(
            AlignedWord(
                text=text,
                start=start,
                end=end,
                # Report where the first wordpiece was actually placed. This
                # differs from the rounded acoustic onset in the special
                # first-word-at-frame-zero case because Moshi inserts EPAD
                # first and shifts the wordpieces by one frame.
                frame_start=token_start,
                piece_ids=tuple(piece_ids),
            )
        )

    return TextAlignment(
        token_ids=tuple(slots),
        words=tuple(aligned_words),
        piece_to_word=tuple(piece_word_ids),
        rounding=TimestampRounding(config.rounding),
        frame_rate=config.frame_rate,
    )


def _align_with_frame_placement(
    spans, lexical_ranges, assigned, normalized_spans, piece_word_ids, num_frames, config
) -> TextAlignment:
    """Team rule (frame_placement.py): each word's first frame is
    round(start / 0.08), never before the previous word's end frame; pieces
    that do not fit spill into the following frames (the next word then starts
    after them). Moshi's EPAD is written in the free frame before each word.
    """
    from .frame_placement import plan_placement

    entries, _ = plan_placement(
        [{"word": text, "start": start, "end": end} for start, end, text in normalized_spans]
    )
    slots = [config.pad_token_id] * num_frames
    aligned_words: list[AlignedWord] = []
    cursor = 0
    for word_index, (entry, piece_ids) in enumerate(zip(entries, assigned)):
        start, end, text = normalized_spans[word_index]
        token_start = max(int(entry["f0"]), cursor)
        if word_index == 0 and token_start == 0 and config.shift_first_word_at_zero:
            slots[0] = config.epad_token_id
            token_start = 1
        elif token_start - 1 >= 0 and slots[token_start - 1] == config.pad_token_id:
            slots[token_start - 1] = config.epad_token_id
        token_end = token_start + len(piece_ids)
        if token_end > num_frames:
            raise TextAlignmentError(
                f"word {text!r} needs frames [{token_start}, {token_end}), "
                f"past target length {num_frames}"
            )
        slots[token_start:token_end] = piece_ids
        cursor = token_end
        aligned_words.append(
            AlignedWord(text=text, start=start, end=end, frame_start=token_start,
                        piece_ids=tuple(piece_ids))
        )
    return TextAlignment(
        token_ids=tuple(slots),
        words=tuple(aligned_words),
        piece_to_word=tuple(piece_word_ids),
        rounding=TimestampRounding(config.rounding),
        frame_rate=config.frame_rate,
    )


def _encode_immutable_proto(tokenizer: Any, text: str) -> Any:
    encode = getattr(tokenizer, "encode", None)
    if encode is None:
        raise TypeError("tokenizer must expose encode(text, out_type='immutable_proto')")
    try:
        return encode(text, out_type="immutable_proto")
    except (TypeError, ValueError) as exc:
        raise TextAlignmentError(
            "SentencePiece tokenizer must support whole-sentence immutable-proto encoding"
        ) from exc


def _piece_field(piece: Any, name: str, index: int, expected_type: type) -> int:
    value = getattr(piece, name, None)
    if isinstance(value, bool) or not isinstance(value, expected_type):
        raise TextAlignmentError(
            f"SentencePiece piece {index} is missing a valid {name!r} field"
        )
    return value


def _utf8_byte_boundaries(text: str) -> dict[int, int]:
    """Map UTF-8 byte boundaries to Python character offsets."""
    boundaries = {0: 0}
    byte_offset = 0
    for char_offset, character in enumerate(text, start=1):
        byte_offset += len(character.encode("utf-8"))
        boundaries[byte_offset] = char_offset
    return boundaries


def timed_word_ranges(text: str) -> tuple[tuple[int, int, str], ...]:
    """Return whitespace words that have letters/digits, in transcript order.

    Forced aligners may omit standalone punctuation tokens such as ``&`` or
    ``-``. Those remain in the original transcript and their SentencePiece
    pieces are attached to a neighboring timed word; they are not assigned an
    independent acoustic timestamp.
    """
    return tuple(
        (match.start(), match.end(), match.group(0))
        for match in re.finditer(r"\S+", text, flags=re.UNICODE)
        if any(character.isalnum() for character in match.group(0))
    )


def _normalise_word_match(text: str) -> str:
    """Compare aligner labels without changing target text or tokenizer input.

    Forced aligners commonly lowercase labels and remove punctuation, including
    internal hyphens or apostrophes (for example ``thirty-seven`` versus
    ``thirtyseven``). Normalize only for validation; the original sentence still
    goes through SentencePiece unchanged.
    """
    value = text.strip().casefold()
    normalized = "".join(
        character
        for character in value
        if not unicodedata.category(character).startswith(("P", "Z", "S"))
    )
    return normalized or value


def _next_free_run(
    slots: list[int],
    *,
    start: int,
    length: int,
    pad_token_id: int,
) -> int | None:
    """Return the first contiguous PAD run at or after ``start``."""
    last_start = len(slots) - length
    for candidate in range(max(0, start), last_start + 1):
        if all(
            slots[frame] == pad_token_id
            for frame in range(candidate, candidate + length)
        ):
            return candidate
    return None


def _finite_nonnegative(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TextAlignmentError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise TextAlignmentError(f"{name} must be finite and non-negative")
    return result
