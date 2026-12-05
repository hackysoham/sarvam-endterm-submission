from dataclasses import dataclass

import pytest
import torch

from sarvam_lora_sft.manifest import WordSpan
from sarvam_lora_sft.stream_builder import (
    SOURCE_EOS_ID,
    STRUCTURAL_PAD_ID,
    StreamBuildError,
    StreamBuilderConfig,
    TrainingStreams,
    build_pair_streams,
    build_streams,
    collate_streams,
    max_target_audio_delay_from_model_delays,
)
from sarvam_lora_sft.text_alignment import TextAlignment, TimestampRounding
from sarvam_lora_sft.timeline import FrameClock, source_eos_frame


@dataclass
class FakePiece:
    id: int
    begin: int
    end: int


@dataclass
class FakeProto:
    pieces: tuple[FakePiece, ...]


class FakeSentencePiece:
    def __init__(self, pieces, eos_id=2):
        self.pieces = tuple(pieces)
        self._eos_id = eos_id

    def encode(self, text, *, out_type):
        assert out_type == "immutable_proto"
        return FakeProto(self.pieces)

    def eos_id(self):
        return self._eos_id


class FakeMimi:
    """Deterministic CPU-only codec fixture; captures the exact input samples."""

    def __init__(self):
        self.inputs = []

    def encode(self, waveform):
        self.inputs.append(waveform.detach().clone())
        frames = (int(waveform.shape[-1]) + 1_919) // 1_920
        codes = torch.empty((1, 16, frames), dtype=torch.long)
        for frame in range(frames):
            # Distinguish source silence frames from valid speech-code fixture.
            mean_abs = float(waveform[..., frame * 1_920 : (frame + 1) * 1_920].abs().mean())
            value = 7 if mean_abs > 0 else 0
            codes[:, :, frame] = value + torch.arange(16)[None, :] * 10
        return codes


def _alignment(frame_count, token_ids=None):
    if token_ids is None:
        token_ids = (3,) * frame_count
    return TextAlignment(
        token_ids=tuple(token_ids),
        words=( ),
        piece_to_word=(),
        rounding=TimestampRounding.FLOOR,
        frame_rate=12.5,
    )


def _config(max_delay=2):
    return StreamBuilderConfig(
        max_target_audio_delay=max_delay,
    )


def test_builds_33_streams_in_exact_channel_order_and_places_source_eos_once():
    target = torch.arange(16 * 3, dtype=torch.long).reshape(16, 3) % 2048
    source = torch.arange(16 * 4, dtype=torch.long).reshape(16, 4) % 2048
    text = _alignment(3, (10, 3, 12))

    built = build_streams(
        text_alignment=text,
        target_audio_codes=target,
        source_audio_codes=source,
        source_valid_duration_seconds=0.16,
        config=_config(),
        text_eos_frame=3,
        text_eos_token_id=2,
        source_silence_codes=torch.full((16,), 77, dtype=torch.long),
    )

    assert built.tokens.shape == (33, 5)
    assert built.total_frames == 5
    assert built.source_eos_frame == 2  # ceil(0.16*12.5) = 2
    assert torch.equal(built.tokens[0, :3], torch.tensor([10, 3, 12]))
    assert built.tokens[0, 3].item() == 2
    assert torch.equal(built.tokens[1:17, :3], target)
    assert torch.equal(built.tokens[17:33, :2], source[:, :2])
    assert torch.all(built.tokens[17:33, 2] == SOURCE_EOS_ID)
    assert torch.equal(built.tokens[17:33, 3], source[:, 3])
    assert torch.all(built.tokens[17:33, 4] == 77)
    assert int((built.tokens[17:33] == SOURCE_EOS_ID).sum()) == 16
    assert torch.all(built.tokens[1:17, 3:] == STRUCTURAL_PAD_ID)


def test_source_silence_is_real_code_and_target_after_source_end_is_untouched():
    target = torch.full((16, 5), 55, dtype=torch.long)
    source = torch.full((16, 2), 22, dtype=torch.long)
    silence = torch.arange(16, dtype=torch.long) + 100
    text = _alignment(5, (3, 3, 3, 3, 3))

    built = build_streams(
        text_alignment=text,
        target_audio_codes=target,
        source_audio_codes=source,
        source_valid_duration_seconds=0.08,
        source_silence_codes=silence,
        config=_config(),
        text_eos_frame=5,
        text_eos_token_id=2,
    )

    assert built.total_frames == 7
    assert torch.all(built.tokens[17:33, 1] == SOURCE_EOS_ID)
    assert torch.equal(built.tokens[17:33, 2], silence)
    assert torch.equal(built.tokens[17:33, 4], silence)
    assert torch.all(built.tokens[1:17, :5] == 55)
    assert torch.all(built.tokens[1:17, 5:] == STRUCTURAL_PAD_ID)
    assert built.tokens[0, 5].item() == 2
    assert built.tokens[0, 6].item() == STRUCTURAL_PAD_ID


def test_missing_post_input_source_silence_codes_are_not_filled_with_minus_one():
    with pytest.raises(StreamBuildError, match="actual post-input Mimi silence codes"):
        build_streams(
            text_alignment=_alignment(3),
            target_audio_codes=torch.zeros(16, 3, dtype=torch.long),
            source_audio_codes=torch.zeros(16, 1, dtype=torch.long),
            source_valid_duration_seconds=0.04,
            config=_config(),
            text_eos_frame=3,
            text_eos_token_id=2,
        )


def test_real_target_silence_token_zero_remains_a_valid_target():
    target = torch.zeros((16, 3), dtype=torch.long)
    source = torch.full((16, 4), 9, dtype=torch.long)

    built = build_streams(
        text_alignment=_alignment(3),
        target_audio_codes=target,
        source_audio_codes=source,
        source_valid_duration_seconds=0.08,
        config=_config(),
        text_eos_frame=3,
        text_eos_token_id=2,
        source_silence_codes=torch.zeros(16, dtype=torch.long),
    )

    assert torch.all(built.tokens[1:17, :3] == 0)
    assert torch.all(built.tokens[1:17, :3] != STRUCTURAL_PAD_ID)


@pytest.mark.parametrize(
    ("duration", "total_frames", "expected"),
    [(0.0, 5, 0), (0.16, 5, 2), (0.8, 5, 4)],
)
def test_source_eos_uses_ceil_then_clamps(duration, total_frames, expected):
    assert source_eos_frame(duration, total_frames) == expected


def test_text_eos_frame_is_required_and_cannot_overwrite_target_positions():
    kwargs = dict(
        text_alignment=_alignment(3),
        target_audio_codes=torch.zeros(16, 3, dtype=torch.long),
        source_audio_codes=torch.zeros(16, 3, dtype=torch.long),
        source_valid_duration_seconds=0.1,
        text_eos_token_id=2,
    )
    with pytest.raises(StreamBuildError, match="configure text_eos_policy"):
        build_streams(**kwargs, config=StreamBuilderConfig(max_target_audio_delay=2))
    with pytest.raises(StreamBuildError, match="at or after target_frames"):
        build_streams(**kwargs, config=_config(), text_eos_frame=2)


def test_invalid_codebook_count_and_out_of_vocab_ids_fail():
    common = dict(
        text_alignment=_alignment(2),
        source_valid_duration_seconds=0.08,
        config=_config(),
        text_eos_frame=2,
        text_eos_token_id=2,
    )
    with pytest.raises(StreamBuildError, match="exactly 16"):
        build_streams(
            target_audio_codes=torch.zeros(15, 2, dtype=torch.long),
            source_audio_codes=torch.zeros(16, 2, dtype=torch.long),
            **common,
        )
    invalid = torch.full((16, 2), 2048, dtype=torch.long)
    with pytest.raises(StreamBuildError, match="ordinary Mimi IDs"):
        build_streams(
            target_audio_codes=invalid,
            source_audio_codes=torch.zeros(16, 2, dtype=torch.long),
            **common,
        )


def test_collator_uses_minus_one_only_for_batch_tail_and_returns_mask():
    first = TrainingStreams(
        tokens=torch.zeros((33, 2), dtype=torch.long),
        target_frames=2,
        total_frames=2,
        source_eos_frame=1,
        text_eos_frame=1,
        aligned_words=(),
    )
    second_tokens = torch.full((33, 4), 8, dtype=torch.long)
    second_tokens[1:17, 2:] = STRUCTURAL_PAD_ID
    second = TrainingStreams(
        tokens=second_tokens,
        target_frames=2,
        total_frames=4,
        source_eos_frame=1,
        text_eos_frame=2,
        aligned_words=(),
    )

    batch = collate_streams((first, second))

    assert batch.tokens.shape == (2, 33, 4)
    assert batch.lengths == (2, 4)
    assert batch.structural_mask.tolist() == [[True, True, False, False], [True] * 4]
    assert torch.all(batch.tokens[0, :, 2:] == STRUCTURAL_PAD_ID)
    # Per-channel target structural padding inside a real sample is not batch padding.
    assert torch.all(batch.tokens[1, 1:17, 2:] == STRUCTURAL_PAD_ID)
    assert batch.structural_mask[1, 2:].all()


def test_pair_builder_uses_per_example_eos_and_preserves_target_samples():
    tokenizer = FakeSentencePiece(
        [FakePiece(10, 0, 5), FakePiece(11, 5, 10)], eos_id=42
    )
    mimi = FakeMimi()
    source = torch.full((1, 1, 2_400), 0.25, dtype=torch.float32)
    target = torch.full((1, 1, 19_200), 0.5, dtype=torch.float32)
    target_before = target.clone()
    source_before = source.clone()
    config = StreamBuilderConfig(
        text_eos_policy="after_target_audio",
        max_target_audio_delay=max_target_audio_delay_from_model_delays(
            [0, 0, *([2] * 15), 0, *([2] * 15)]
        ),
    )

    built = build_pair_streams(
        target_text="hello world",
        target_words=(
            WordSpan(0.08, 0.24, "hello"),
            WordSpan(0.4, 0.64, "world"),
        ),
        target_waveform=target,
        source_waveform=source,
        source_valid_duration_seconds=0.08,
        tokenizer=tokenizer,
        mimi=mimi,
        config=config,
    )

    assert built.tokens.shape == (33, 12)
    assert torch.equal(target, target_before)
    assert torch.equal(source, source_before)
    # The target is encoded at its exact supplied length; only source input gets
    # temporary zero-extension to make post-input silence tokens for the timeline.
    assert mimi.inputs[0].shape[-1] == 19_200
    assert mimi.inputs[1].shape[-1] == 12 * 1_920
    assert torch.equal(mimi.inputs[0], target_before)
    assert torch.equal(mimi.inputs[1][..., : source.shape[-1]], source_before)
    assert torch.count_nonzero(mimi.inputs[1][..., source.shape[-1] :]) == 0
    assert built.text_eos_frame == built.target_frames == 10
    assert built.tokens[0, 10].item() == tokenizer.eos_id()
    assert torch.all(built.tokens[0, 11:] == STRUCTURAL_PAD_ID)
    assert torch.all(built.tokens[1:17, 10:] == STRUCTURAL_PAD_ID)
    assert built.total_frames == built.target_frames + 2
    assert built.tokens[17, built.source_eos_frame].item() == SOURCE_EOS_ID
    assert torch.all(built.tokens[17:33, 10:] >= 0)


def test_pair_builder_fails_if_eos_policy_is_unset():
    tokenizer = FakeSentencePiece([FakePiece(10, 0, 4)])
    mimi = FakeMimi()
    waveform = torch.ones((1, 1, 1_920), dtype=torch.float32)
    with pytest.raises(StreamBuildError, match="requires text_eos_policy"):
        build_pair_streams(
            target_text="word",
            target_words=(WordSpan(0.08, 0.16, "word"),),
            target_waveform=waveform,
            source_waveform=waveform,
            source_valid_duration_seconds=0.08,
            tokenizer=tokenizer,
            mimi=mimi,
            config=StreamBuilderConfig(max_target_audio_delay=2),
        )


def test_target_eos_must_be_separate_from_the_supplied_target_waveform():
    with pytest.raises(StreamBuildError, match="at or after target_frames"):
        build_streams(
            text_alignment=_alignment(2),
            target_audio_codes=torch.zeros(16, 2, dtype=torch.long),
            source_audio_codes=torch.zeros(16, 2, dtype=torch.long),
            source_valid_duration_seconds=0.04,
            config=_config(),
            text_eos_frame=1,
            text_eos_token_id=2,
        )


def test_delay_tail_keeps_every_real_target_code_inside_lm_undelay_mask():
    target_frames = 5
    delays = [0, 0, *([2] * 15), 0, *([2] * 15)]
    max_delay = max_target_audio_delay_from_model_delays(delays)
    target = torch.ones((16, target_frames), dtype=torch.long)
    source = torch.ones((16, target_frames + max_delay), dtype=torch.long)
    built = build_streams(
        text_alignment=_alignment(target_frames),
        target_audio_codes=target,
        source_audio_codes=source,
        source_valid_duration_seconds=0.16,
        config=StreamBuilderConfig(
            text_eos_policy="after_target_audio",
            max_target_audio_delay=max_delay,
        ),
        text_eos_token_id=42,
    )

    assert built.total_frames == target_frames + 2
    # LMModel.forward invalidates the last delay positions per codebook.
    lm_audio_mask = torch.ones((16, built.total_frames), dtype=torch.bool)
    for index, delay in enumerate(delays[1:17]):
        if delay:
            lm_audio_mask[index, -delay:] = False
    real_target_positions = built.tokens[1:17] != STRUCTURAL_PAD_ID
    assert torch.all(lm_audio_mask[real_target_positions])
    assert torch.all(built.tokens[1:17, target_frames:] == STRUCTURAL_PAD_ID)
    assert built.tokens[0, target_frames].item() == 42
    assert torch.all(built.tokens[0, target_frames + 1 :] == STRUCTURAL_PAD_ID)


def test_after_target_audio_eos_policy_resolves_separately_for_each_length():
    config = StreamBuilderConfig(
        text_eos_policy="after_target_audio",
        max_target_audio_delay=2,
    )
    for target_frames in (2, 5):
        built = build_streams(
            text_alignment=_alignment(target_frames),
            target_audio_codes=torch.ones((16, target_frames), dtype=torch.long),
            source_audio_codes=torch.ones((16, target_frames + 2), dtype=torch.long),
            source_valid_duration_seconds=0.08,
            config=config,
            text_eos_token_id=42,
        )
        assert built.text_eos_frame == target_frames
        assert built.tokens[0, target_frames].item() == 42
        assert built.total_frames == target_frames + 2


def test_config_rejects_non_80ms_clock():
    with pytest.raises(ValueError, match="frame_samples must equal"):
        FrameClock(sample_rate=24_000, frame_rate=12.5, frame_samples=1_600)
