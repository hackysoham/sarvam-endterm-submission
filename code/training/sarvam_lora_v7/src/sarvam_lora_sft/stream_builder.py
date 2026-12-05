"""Assemble teacher-forced Hibiki-Zero multistream input tensors.

Provenance: Moshi paper §3.4.4 is the closest published recipe for the text
stream. It is not proven to be Hibiki-Zero's exact SFT packing. The
``after_target_audio`` EOS policy is an engineering assumption motivated by the
pinned Hibiki-Zero 0.0.4 ``decode_outputs`` in
``hibiki_zero/inference.py`` at commit
``871e89d078202c7d9d18d0924bd76cf161cd6606``. It crops decoded audio at
``eos_idx * sample_rate / frame_rate``. This is not a published SFT rule.
Low-level callers may instead provide a per-call explicit EOS frame. This
module does not add silence to, shift, crop, or rewrite the supplied target
waveform. Mimi's configured codebook delays are left to ``LMModel.forward``;
this builder only appends loss-invalid context frames and never shifts targets.

The channel order is fixed to [text, 16 target-audio codebooks, 16 source-audio
codebooks]. Source frames after its valid duration contain actual Mimi silence
codes, not ``-1``. ``-1`` is reserved for missing target stream positions and
later batch-structural padding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import torch
from torch import Tensor

from .manifest import WordSpan
from .text_alignment import (
    AlignedWord,
    TextAlignment,
    TextAlignmentConfig,
    align_sentencepiece_words,
)
from .timeline import FrameClock, source_eos_frame


TEXT_CHANNELS = 1
AUDIO_CODEBOOKS = 16
STREAM_CHANNELS = TEXT_CHANNELS + 2 * AUDIO_CODEBOOKS
TEXT_PAD_ID = 3
TEXT_EPAD_ID = 0
SOURCE_EOS_ID = 2_048
STRUCTURAL_PAD_ID = -1


class StreamBuildError(ValueError):
    """Raised when a sample cannot be represented without losing a token."""


@dataclass(frozen=True)
class StreamBuilderConfig:
    """EOS policy and model/timeline settings for one builder invocation.

    ``text_eos_policy="after_target_audio"`` resolves each example's EOS to
    that example's own target Mimi frame count. The policy must be configured
    for ``build_pair_streams``; there is no static global EOS frame. A low-level
    per-call frame override is available on ``build_streams`` for tests.
    ``max_target_audio_delay`` must be populated from the loaded LM's
    configured delays (the pinned checkpoint's target-channel maximum is 2).
    The builder does not apply those delays; it appends masked right context so
    ``LMModel.forward`` can undelay logits without masking real target frames.
    """

    text_eos_policy: Literal["after_target_audio"] | None = None
    max_target_audio_delay: int | None = None
    clock: FrameClock = FrameClock()
    audio_codebooks: int = AUDIO_CODEBOOKS
    audio_vocab_size: int = 2_048
    text_vocab_size: int = 48_000
    source_eos_token_id: int = SOURCE_EOS_ID
    structural_pad_id: int = STRUCTURAL_PAD_ID
    text_alignment: TextAlignmentConfig = TextAlignmentConfig()

    def __post_init__(self) -> None:
        if self.audio_codebooks != AUDIO_CODEBOOKS:
            raise ValueError("this builder requires exactly 16 target and 16 source codebooks")
        if self.audio_vocab_size != 2_048:
            raise ValueError("Hibiki-Zero audio_vocab_size must be exactly 2048")
        if self.text_vocab_size <= 0:
            raise ValueError("text_vocab_size must be positive")
        if self.source_eos_token_id != SOURCE_EOS_ID:
            raise ValueError("Hibiki-Zero source EOS must be exactly 2048")
        if self.structural_pad_id != STRUCTURAL_PAD_ID:
            raise ValueError("structural padding must use the model zero-token ID -1")
        if self.text_alignment.pad_token_id != TEXT_PAD_ID:
            raise ValueError("Hibiki-Zero text PAD must be exactly 3")
        if self.text_alignment.epad_token_id != TEXT_EPAD_ID:
            raise ValueError("Hibiki-Zero text EPAD must be exactly 0")
        if not math.isclose(
            self.text_alignment.frame_rate,
            self.clock.frame_rate,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("text alignment and audio timeline frame rates must match")
        if self.text_eos_policy not in (None, "after_target_audio"):
            raise ValueError("text_eos_policy must be None or 'after_target_audio'")
        if self.max_target_audio_delay is not None and (
            isinstance(self.max_target_audio_delay, bool)
            or not isinstance(self.max_target_audio_delay, int)
            or self.max_target_audio_delay < 0
        ):
            raise ValueError("max_target_audio_delay must be a non-negative integer")


@dataclass(frozen=True)
class TrainingStreams:
    """One unbatched model input, plus explicit timeline metadata."""

    tokens: Tensor
    target_frames: int
    total_frames: int
    source_eos_frame: int
    text_eos_frame: int
    aligned_words: tuple[AlignedWord, ...]


@dataclass(frozen=True)
class PaddedStreamBatch:
    """Batch tensor with a separate mask for batch-only structural padding."""

    tokens: Tensor
    structural_mask: Tensor
    lengths: tuple[int, ...]


def build_streams(
    *,
    text_alignment: TextAlignment,
    target_audio_codes: Tensor,
    source_audio_codes: Tensor,
    source_valid_duration_seconds: float,
    config: StreamBuilderConfig,
    text_eos_token_id: int | None = None,
    text_eos_frame: int | None = None,
    source_silence_codes: Tensor | Sequence[int] | None = None,
) -> TrainingStreams:
    """Build [33, T] tokens from pre-encoded Mimi streams.

    Audio inputs may be ``[16, T]`` or ``[1, 16, T]``. The target's real audio
    extent is its code length; later target-audio positions are ``-1``. The
    sequence extends through ``target_frames + max_target_audio_delay`` so all
    real target frames survive LMModel's final undelay mask. The source code
    tensor should include post-input silence codes when available. If it ends
    before the complete timeline, the caller must provide actual silence code
    IDs (one 16-ID vector or a ``[16, remaining_frames]`` tensor); structural
    ``-1`` is never used to represent source silence.
    """
    if config.max_target_audio_delay is None:
        raise StreamBuildError(
            "max_target_audio_delay must come from the loaded LM's configured delays"
        )
    if text_eos_token_id is None:
        raise StreamBuildError(
            "text_eos_token_id must come from the actual SentencePiece tokenizer"
        )
    if isinstance(text_eos_token_id, bool) or not isinstance(text_eos_token_id, int):
        raise StreamBuildError("text_eos_token_id must be an integer")
    if text_eos_token_id < 0:
        raise StreamBuildError("text_eos_token_id must be non-negative")
    if text_eos_token_id in (
        config.text_alignment.pad_token_id,
        config.text_alignment.epad_token_id,
    ):
        raise StreamBuildError("text EOS ID must differ from PAD and EPAD")
    if text_eos_token_id >= config.text_vocab_size:
        raise StreamBuildError("text_eos_token_id is outside text_vocab_size")

    target = _as_codebook_time(target_audio_codes, "target_audio_codes")
    source = _as_codebook_time(source_audio_codes, "source_audio_codes")
    if target.shape[0] != AUDIO_CODEBOOKS or source.shape[0] != AUDIO_CODEBOOKS:
        raise StreamBuildError("target and source audio must each have exactly 16 codebooks")
    if target.device != source.device:
        raise StreamBuildError("target and source audio codes must be on the same device")
    _validate_audio_ids(target, "target_audio_codes", config)
    _validate_audio_ids(source, "source_audio_codes", config)

    target_frames = int(target.shape[1])
    if target_frames < 1:
        raise StreamBuildError("target_audio_codes must contain at least one frame")
    if len(text_alignment.token_ids) != target_frames:
        raise StreamBuildError(
            "text alignment length must equal the target Mimi frame count "
            f"({len(text_alignment.token_ids)} != {target_frames})"
        )
    text_eos_frame = _resolve_text_eos_frame(
        config, target_frames, explicit_override=text_eos_frame
    )
    if text_eos_frame < target_frames:
        raise StreamBuildError(
            "text_eos_frame must be at or after target_frames; it may not overwrite "
            "a target text/audio position"
        )

    total_frames = max(
        target_frames + config.max_target_audio_delay,
        int(source.shape[1]),
        text_eos_frame + 1,
    )
    if total_frames < 1:
        raise StreamBuildError("the combined stream must contain at least one frame")
    source_eos = source_eos_frame(
        source_valid_duration_seconds, total_frames, config.clock
    )

    source = _extend_source_with_silence(
        source,
        total_frames,
        source_silence_codes=source_silence_codes,
        config=config,
    )
    # Source EOS is a deliberate boundary marker replacing the encoded source
    # value at this boundary, and is written exactly once to every source book.
    source[:, source_eos] = config.source_eos_token_id

    tokens = torch.full(
        (STREAM_CHANNELS, total_frames),
        config.structural_pad_id,
        dtype=torch.long,
        device=target.device,
    )
    text_ids = torch.as_tensor(
        text_alignment.token_ids, dtype=torch.long, device=target.device
    )
    if torch.any(text_ids < 0):
        raise StreamBuildError("aligned in-utterance text IDs must be non-negative")
    if torch.any(text_ids == text_eos_token_id):
        raise StreamBuildError("a wordpiece collides with the configured text EOS ID")
    if torch.any(text_ids >= config.text_vocab_size):
        raise StreamBuildError(
            f"text alignment contains an ID outside the configured "
            f"{config.text_vocab_size}-token vocabulary"
        )

    # Target PAD/EPAD gaps are in-utterance labels and remain valid. Target
    # Mimi silence code IDs are copied verbatim and remain valid as well.
    tokens[0, :target_frames] = text_ids
    tokens[0, text_eos_frame] = text_eos_token_id
    tokens[1 : 1 + AUDIO_CODEBOOKS, :target_frames] = target
    tokens[1 + AUDIO_CODEBOOKS :, :total_frames] = source

    return TrainingStreams(
        tokens=tokens,
        target_frames=target_frames,
        total_frames=total_frames,
        source_eos_frame=source_eos,
        text_eos_frame=text_eos_frame,
        aligned_words=text_alignment.words,
    )


def build_pair_streams(
    *,
    target_text: str,
    target_words: Sequence[WordSpan],
    target_waveform: Tensor,
    source_waveform: Tensor,
    source_valid_duration_seconds: float,
    tokenizer: Any,
    mimi: Any,
    config: StreamBuilderConfig,
) -> TrainingStreams:
    """Encode local mono waveforms and assemble a pair without editing either.

    The target waveform is passed to ``mimi.encode`` exactly as supplied. Its
    EOS ID is read from ``tokenizer.eos_id()``. Source-only zero extension is
    made in a temporary tensor solely so that the source conditioning stream
    has real encoded silence tokens through the target, EOS, and delay-tail
    timeline. No waveform file is written or changed.
    """
    if config.max_target_audio_delay is None:
        raise StreamBuildError(
            "max_target_audio_delay must come from the loaded LM's configured delays"
        )
    if config.text_eos_policy is None:
        raise StreamBuildError(
            "build_pair_streams requires text_eos_policy='after_target_audio'"
        )
    eos_token_id = _sentencepiece_eos_id(tokenizer)
    target_input = _mono_batch(target_waveform, "target_waveform").clone()
    source_input = _mono_batch(source_waveform, "source_waveform").clone()
    source_duration = _finite_nonnegative(
        source_valid_duration_seconds, "source_valid_duration_seconds"
    )
    source_waveform_duration = int(source_input.shape[-1]) / config.clock.sample_rate
    if source_duration > source_waveform_duration + 1e-9:
        raise StreamBuildError(
            "source_valid_duration_seconds exceeds the supplied source waveform duration"
        )

    target_codes = _encode_mimi(mimi, target_input, "target")
    target_frames = int(target_codes.shape[1])
    expected_target_frames = config.clock.frames_for_samples(int(target_input.shape[-1]))
    if target_frames != expected_target_frames:
        raise StreamBuildError(
            "Mimi target frame count does not match the 80 ms waveform timeline "
            f"({target_frames} != {expected_target_frames}); refusing implicit crop/pad"
        )
    text_eos_frame = _resolve_text_eos_frame(config, target_frames)
    if text_eos_frame < target_frames:
        raise StreamBuildError(
            "text_eos_frame must be at or after target_frames; it may not overwrite "
            "target text or audio"
        )

    source_input_frames = config.clock.frames_for_samples(int(source_input.shape[-1]))
    source_valid_frames = config.clock.frames_for_duration_ceil(source_duration)
    total_frames = max(
        target_frames,
        target_frames + config.max_target_audio_delay,
        source_input_frames,
        source_valid_frames + 1,
        text_eos_frame + 1,
    )
    desired_source_samples = total_frames * config.clock.frame_samples
    if int(source_input.shape[-1]) > desired_source_samples:
        raise StreamBuildError("combined timeline would crop the supplied source waveform")
    source_for_codec = torch.nn.functional.pad(
        source_input, (0, desired_source_samples - int(source_input.shape[-1]))
    )
    source_codes = _encode_mimi(mimi, source_for_codec, "source")
    if int(source_codes.shape[1]) != total_frames:
        raise StreamBuildError(
            "Mimi source frame count does not match the explicitly padded source timeline "
            f"({int(source_codes.shape[1])} != {total_frames})"
        )

    alignment = align_sentencepiece_words(
        tokenizer,
        target_text,
        target_words,
        target_frames,
        config=config.text_alignment,
        forbidden_token_ids=(eos_token_id,),
    )
    return build_streams(
        text_alignment=alignment,
        target_audio_codes=target_codes,
        source_audio_codes=source_codes,
        source_valid_duration_seconds=source_duration,
        config=config,
        text_eos_token_id=eos_token_id,
        text_eos_frame=text_eos_frame,
    )


def collate_streams(samples: Sequence[TrainingStreams | Tensor]) -> PaddedStreamBatch:
    """Right-pad independent samples with ``-1`` and return a batch-only mask.

    Within each sample, source silence remains non-negative Mimi codes and
    target post-waveform positions remain per-channel ``-1``. The returned
    structural mask is false only for newly added batch-tail positions.
    """
    if not samples:
        raise ValueError("samples must not be empty")
    tensors = [
        sample.tokens if isinstance(sample, TrainingStreams) else sample
        for sample in samples
    ]
    for index, tensor in enumerate(tensors):
        if not isinstance(tensor, Tensor) or tensor.ndim != 2:
            raise TypeError(f"samples[{index}] must contain a [33, T] tensor")
        if tensor.shape[0] != STREAM_CHANNELS or tensor.shape[1] < 1:
            raise ValueError(f"samples[{index}] must have shape [33, positive T]")
    device = tensors[0].device
    if any(tensor.device != device for tensor in tensors):
        raise ValueError("all stream samples must be on the same device")
    lengths = tuple(int(tensor.shape[1]) for tensor in tensors)
    max_frames = max(lengths)
    batch = torch.full(
        (len(tensors), STREAM_CHANNELS, max_frames),
        STRUCTURAL_PAD_ID,
        dtype=torch.long,
        device=device,
    )
    structural_mask = torch.zeros(
        (len(tensors), max_frames), dtype=torch.bool, device=device
    )
    for index, (tensor, length) in enumerate(zip(tensors, lengths)):
        batch[index, :, :length] = tensor.to(dtype=torch.long)
        structural_mask[index, :length] = True
    return PaddedStreamBatch(batch, structural_mask, lengths)


def max_target_audio_delay_from_model_delays(delays: Sequence[int]) -> int:
    """Read the maximum delay for the 16 target-audio channels from LM config.

    Moshi's channel order starts with text, followed by target audio. The target
    codebook delays therefore occupy ``delays[1:17]``. Call this with the
    loaded LM's configured ``delays`` rather than copying a checkpoint-specific
    constant into a data pipeline.
    """
    if len(delays) < 1 + AUDIO_CODEBOOKS:
        raise ValueError(
            "configured delays must include text plus all 16 target-audio channels"
        )
    target_delays = tuple(delays[1 : 1 + AUDIO_CODEBOOKS])
    if any(
        isinstance(delay, bool) or not isinstance(delay, int) or delay < 0
        for delay in target_delays
    ):
        raise ValueError("target-audio delays must be non-negative integers")
    return max(target_delays)


def _resolve_text_eos_frame(
    config: StreamBuilderConfig,
    target_frames: int,
    *,
    explicit_override: int | None = None,
) -> int:
    """Resolve a per-example EOS frame only from an explicit policy/override."""
    if explicit_override is not None:
        frame = explicit_override
    elif config.text_eos_policy == "after_target_audio":
        frame = target_frames
    else:
        raise StreamBuildError(
            "configure text_eos_policy='after_target_audio' or pass a per-call EOS frame override"
        )
    if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
        raise StreamBuildError("text EOS frame must be a non-negative integer")
    return frame


def _sentencepiece_eos_id(tokenizer: Any) -> int:
    """Read EOS from the actual tokenizer object; never assume its numeric ID."""
    value = getattr(tokenizer, "eos_id", None)
    if callable(value):
        value = value()
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise StreamBuildError(
            "SentencePiece tokenizer must provide a valid eos_id() for text supervision"
        )
    return value


def _as_codebook_time(codes: Tensor, name: str) -> Tensor:
    if not isinstance(codes, Tensor):
        codes = torch.as_tensor(codes)
    if codes.ndim == 3:
        if codes.shape[0] != 1:
            raise StreamBuildError(f"{name} batch dimension must be exactly one")
        codes = codes[0]
    if codes.ndim != 2:
        raise StreamBuildError(f"{name} must have shape [16, T] or [1, 16, T]")
    if codes.dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise StreamBuildError(f"{name} must contain integer token IDs")
    return codes.to(dtype=torch.long)


def _validate_audio_ids(codes: Tensor, name: str, config: StreamBuilderConfig) -> None:
    if codes.shape[0] != AUDIO_CODEBOOKS:
        return
    if codes.numel() == 0:
        raise StreamBuildError(f"{name} must contain at least one frame")
    if torch.any(codes < 0) or torch.any(codes >= config.audio_vocab_size):
        raise StreamBuildError(
            f"{name} must contain ordinary Mimi IDs in "
            f"[0, {config.audio_vocab_size})"
        )


def _extend_source_with_silence(
    source: Tensor,
    total_frames: int,
    *,
    source_silence_codes: Tensor | Sequence[int] | None,
    config: StreamBuilderConfig,
) -> Tensor:
    current_frames = int(source.shape[1])
    if current_frames >= total_frames:
        return source[:, :total_frames].clone()
    if source_silence_codes is None:
        raise StreamBuildError(
            "source stream ends before the combined timeline; provide actual "
            "post-input Mimi silence codes, not structural -1 padding"
        )
    silence = torch.as_tensor(source_silence_codes, device=source.device)
    if silence.dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise StreamBuildError("source_silence_codes must contain integer token IDs")
    silence = silence.to(dtype=torch.long)
    missing = total_frames - current_frames
    if silence.ndim == 1 and tuple(silence.shape) == (AUDIO_CODEBOOKS,):
        silence = silence[:, None].expand(-1, missing)
    elif silence.ndim == 2 and silence.shape[0] == AUDIO_CODEBOOKS:
        if silence.shape[1] == 1:
            silence = silence.expand(-1, missing)
        elif silence.shape[1] != missing:
            raise StreamBuildError(
                "source_silence_codes must be [16], [16, 1], or "
                f"[16, {missing}]"
            )
    else:
        raise StreamBuildError(
            "source_silence_codes must have shape [16], [16, 1], or [16, missing_frames]"
        )
    _validate_audio_ids(silence, "source_silence_codes", config)
    return torch.cat((source, silence), dim=1)


def _mono_batch(waveform: Tensor, name: str) -> Tensor:
    if not isinstance(waveform, Tensor):
        waveform = torch.as_tensor(waveform)
    if waveform.ndim == 1:
        waveform = waveform[None, None, :]
    elif waveform.ndim == 2 and waveform.shape[0] == 1:
        waveform = waveform[None, :, :]
    elif waveform.ndim == 3 and tuple(waveform.shape[:2]) == (1, 1):
        pass
    else:
        raise StreamBuildError(
            f"{name} must be mono with shape [samples], [1, samples], or [1,1,samples]"
        )
    if waveform.shape[-1] < 1:
        raise StreamBuildError(f"{name} must contain at least one sample")
    if not waveform.dtype.is_floating_point:
        raise StreamBuildError(f"{name} must be floating-point audio")
    if not torch.isfinite(waveform).all():
        raise StreamBuildError(f"{name} contains non-finite samples")
    return waveform


def _encode_mimi(mimi: Any, waveform: Tensor, name: str) -> Tensor:
    encode = getattr(mimi, "encode", None)
    if encode is None:
        raise TypeError("mimi must expose encode(waveform)")
    reset_streaming = getattr(mimi, "reset_streaming", None)
    # The supported offline Mimi path leaves _streaming_state=None, and
    # reset_streaming() raises when no streaming context is active. Reset only
    # an already-active state; do not enter streaming mode for these full WAVs.
    streaming_state = getattr(mimi, "_streaming_state", None)
    if callable(reset_streaming) and streaming_state is not None:
        reset_streaming()
    try:
        with torch.no_grad():
            codes = encode(waveform)
    finally:
        streaming_state = getattr(mimi, "_streaming_state", None)
        if callable(reset_streaming) and streaming_state is not None:
            reset_streaming()
    codes = _as_codebook_time(codes, f"{name}_audio_codes")
    if codes.shape[0] != AUDIO_CODEBOOKS:
        raise StreamBuildError(
            f"Mimi {name} encoding must contain exactly {AUDIO_CODEBOOKS} codebooks"
        )
    if codes.shape[1] < 1:
        raise StreamBuildError(f"Mimi {name} encoding contains no frames")
    if torch.any(codes < 0) or torch.any(codes >= 2_048):
        raise StreamBuildError("Mimi returned an ID outside the ordinary 0..2047 range")
    return codes


def encode_mimi_offline(mimi: Any, waveform: Tensor, *, name: str = "audio") -> Tensor:
    """Encode a complete waveform without entering a streaming Mimi context."""
    return _encode_mimi(mimi, waveform, name)


def _finite_nonnegative(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return result
