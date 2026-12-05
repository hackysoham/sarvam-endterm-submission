from dataclasses import dataclass

import pytest

from sarvam_lora_sft.manifest import WordSpan
from sarvam_lora_sft.text_alignment import (
    TextAlignmentConfig,
    TextAlignmentError,
    TimestampRounding,
    align_sentencepiece_words,
    timestamp_to_frame,
)


@dataclass
class FakePiece:
    id: int
    begin: int
    end: int


@dataclass
class FakeProto:
    pieces: tuple[FakePiece, ...]


class FakeSentencePiece:
    """Mimic the immutable-proto interface with UTF-8 byte offsets."""

    def __init__(self, pieces):
        self.proto = FakeProto(tuple(pieces))
        self.calls = []

    def encode(self, text, *, out_type):
        self.calls.append((text, out_type))
        assert out_type == "immutable_proto"
        return self.proto


def test_floor_default_and_configurable_timestamp_rounding():
    assert timestamp_to_frame(0.159) == 1
    assert timestamp_to_frame(0.159, rounding=TimestampRounding.CEIL) == 2
    assert timestamp_to_frame(0.12, rounding=TimestampRounding.NEAREST) == 2
    assert timestamp_to_frame(0.04, rounding=TimestampRounding.NEAREST) == 1


def test_whole_sentence_offsets_map_pieces_to_timed_words_and_moshi_padding():
    tokenizer = FakeSentencePiece(
        [
            FakePiece(10, 0, 5),  # "Hello"
            FakePiece(11, 5, 6),  # ","; included in first timed word
            FakePiece(12, 6, 12),  # " world"
            FakePiece(13, 12, 13),  # "!"
        ]
    )
    words = (WordSpan(0.0, 0.4, "Hello,"), WordSpan(0.4, 0.8, "world!"))

    aligned = align_sentencepiece_words(
        tokenizer,
        "Hello, world!",
        words,
        num_frames=12,
    )

    assert tokenizer.calls == [("Hello, world!", "immutable_proto")]
    assert aligned.token_ids[:6] == (0, 10, 11, 3, 0, 12)
    assert aligned.token_ids[6:8] == (13, 3)
    assert aligned.words[0].piece_ids == (10, 11)
    assert aligned.words[1].piece_ids == (12, 13)
    assert aligned.piece_to_word == (0, 0, 1, 1)


def test_non_ascii_immutable_offsets_are_interpreted_as_utf8_bytes():
    text = "café bon"
    first_end = len("café".encode("utf-8"))
    full_end = len(text.encode("utf-8"))
    tokenizer = FakeSentencePiece(
        [FakePiece(10, 0, first_end), FakePiece(11, first_end, full_end)]
    )
    words = (WordSpan(0.16, 0.4, "café"), WordSpan(0.48, 0.8, "bon"))

    aligned = align_sentencepiece_words(tokenizer, text, words, num_frames=12)

    assert aligned.words[0].frame_start == 2
    assert aligned.words[1].frame_start == 6
    assert aligned.token_ids[2] == 10
    assert aligned.token_ids[5] == 0  # EPAD just before the next word
    assert aligned.token_ids[6] == 11


def test_first_word_at_frame_zero_uses_epad_then_shifts_piece():
    tokenizer = FakeSentencePiece([FakePiece(10, 0, 4)])

    aligned = align_sentencepiece_words(
        tokenizer, "word", (WordSpan(0.0, 0.2, "word"),), num_frames=3
    )

    assert aligned.token_ids == (0, 10, 3)
    assert aligned.words[0].frame_start == 1


def test_epad_is_skipped_when_it_would_overwrite_previous_wordpiece():
    # First word occupies frames 1 and 2; next word starts at frame 3, so
    # Moshi's optional EPAD slot is occupied by the previous word's second piece.
    tokenizer = FakeSentencePiece(
        [FakePiece(10, 0, 2), FakePiece(11, 2, 3), FakePiece(12, 4, 7)]
    )
    words = (WordSpan(0.0, 0.2, "one"), WordSpan(0.24, 0.5, "two"))

    aligned = align_sentencepiece_words(tokenizer, "one two", words, num_frames=7)

    assert aligned.token_ids[2] == 11
    assert aligned.token_ids[3] == 12
    assert 0 not in aligned.token_ids[2:4]


def test_wordpiece_collision_is_rejected_without_overwrite():
    tokenizer = FakeSentencePiece(
        [FakePiece(10, 0, 3), FakePiece(11, 4, 7)]
    )
    words = (WordSpan(0.0, 0.2, "one"), WordSpan(0.08, 0.4, "two"))

    with pytest.raises(TextAlignmentError, match="collision"):
        align_sentencepiece_words(tokenizer, "one two", words, num_frames=6)


def test_shift_forward_preserves_colliding_wordpieces_without_overwrite():
    tokenizer = FakeSentencePiece(
        [FakePiece(10, 0, 3), FakePiece(11, 4, 7)]
    )
    words = (WordSpan(0.0, 0.2, "one"), WordSpan(0.08, 0.4, "two"))

    aligned = align_sentencepiece_words(
        tokenizer,
        "one two",
        words,
        num_frames=6,
        config=TextAlignmentConfig(collision_policy="shift_forward"),
    )

    assert aligned.token_ids[0] == 0  # EPAD
    assert aligned.token_ids[1] == 10
    assert aligned.token_ids[2] == 11
    assert aligned.words[1].frame_start == 2


def test_subpiece_overflow_is_rejected():
    tokenizer = FakeSentencePiece([FakePiece(10, 0, 3), FakePiece(11, 0, 3)])

    with pytest.raises(TextAlignmentError, match="past target length"):
        align_sentencepiece_words(
            tokenizer,
            "word",
            (WordSpan(0.0, 0.2, "word"),),
            num_frames=2,
        )


def test_sentencepiece_piece_spanning_two_timed_words_is_rejected():
    tokenizer = FakeSentencePiece([FakePiece(10, 0, 7)])

    with pytest.raises(TextAlignmentError, match="crosses timed word boundaries"):
        align_sentencepiece_words(
            tokenizer,
            "one two",
            (WordSpan(0.0, 0.2, "one"), WordSpan(0.3, 0.6, "two")),
            num_frames=8,
        )


def test_span_text_mismatch_and_reserved_wordpiece_ids_fail_closed():
    tokenizer = FakeSentencePiece([FakePiece(3, 0, 4)])
    with pytest.raises(TextAlignmentError, match="does not match"):
        align_sentencepiece_words(
            tokenizer,
            "word",
            (WordSpan(0.0, 0.2, "other"),),
            num_frames=3,
        )

    tokenizer = FakeSentencePiece([FakePiece(0, 0, 4)])
    with pytest.raises(TextAlignmentError, match="reserved token"):
        align_sentencepiece_words(
            tokenizer,
            "word",
            (WordSpan(0.0, 0.2, "word"),),
            num_frames=3,
        )


def test_aligner_labels_may_strip_edge_punctuation_without_editing_text():
    tokenizer = FakeSentencePiece(
        [
            FakePiece(10, 0, 6),  # "Hello,"
            FakePiece(11, 6, 12),  # " world"
            FakePiece(12, 12, 13),  # "!"
        ]
    )
    aligned = align_sentencepiece_words(
        tokenizer,
        "Hello, world!",
        (WordSpan(0.16, 0.32, "hello"), WordSpan(0.48, 0.72, "world")),
        num_frames=12,
    )

    assert tokenizer.calls[0][0] == "Hello, world!"
    assert aligned.words[0].text == "Hello,"
    assert aligned.words[1].text == "world!"


def test_aligner_labels_may_remove_internal_punctuation_without_editing_text():
    tokenizer = FakeSentencePiece(
        [
            FakePiece(10, 0, 6),  # "thirty"
            FakePiece(11, 6, 12),  # "-seven"
        ]
    )
    aligned = align_sentencepiece_words(
        tokenizer,
        "thirty-seven",
        (WordSpan(0.16, 0.72, "thirtyseven"),),
        num_frames=12,
    )

    assert tokenizer.calls[0][0] == "thirty-seven"
    assert aligned.words[0].text == "thirty-seven"
    assert aligned.words[0].piece_ids == (10, 11)


def test_standalone_punctuation_is_attached_to_a_timed_word_without_editing_text():
    tokenizer = FakeSentencePiece(
        [
            FakePiece(10, 0, 4),  # "Food"
            FakePiece(11, 4, 6),  # " &"
            FakePiece(12, 6, 13),  # " Public"
        ]
    )
    aligned = align_sentencepiece_words(
        tokenizer,
        "Food & Public",
        (WordSpan(0.0, 0.4, "Food"), WordSpan(1.0, 1.4, "Public")),
        num_frames=20,
    )

    assert tokenizer.calls[0][0] == "Food & Public"
    assert [word.text for word in aligned.words] == ["Food", "Public"]
    assert aligned.words[0].piece_ids == (10,)
    assert aligned.words[1].piece_ids == (11, 12)


def test_rounding_policy_is_recorded_and_out_of_range_start_fails():
    tokenizer = FakeSentencePiece([FakePiece(10, 0, 4)])
    aligned = align_sentencepiece_words(
        tokenizer,
        "word",
        (WordSpan(0.159, 0.3, "word"),),
        num_frames=4,
        config=TextAlignmentConfig(rounding=TimestampRounding.CEIL),
    )
    assert aligned.words[0].frame_start == 2
    assert aligned.rounding is TimestampRounding.CEIL

    with pytest.raises(TextAlignmentError, match="outside"):
        align_sentencepiece_words(
            tokenizer,
            "word",
            (WordSpan(1.0, 1.2, "word"),),
            num_frames=4,
        )
