"""Losses for the supervised text and audio heads of Moshi's LM output.

The model output is already aligned to the input time axis. This module does
not shift targets; it applies the output masks (and any caller-provided masks)
to that aligned axis before computing cross-entropy.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class LossResult:
    """Differentiable losses plus counts of the targets used for each head."""

    total: Tensor
    text_loss: Tensor
    audio_loss: Tensor
    codebook_losses: tuple[Tensor, ...]
    text_count: int
    codebook_counts: tuple[int, ...]
    # Native-objective values (no critical-token weighting). Equal to ``total``
    # and ``text_loss`` when no text token weights are supplied. Use these to
    # compare runs that use different objectives.
    native_total: Tensor | None = None
    native_text_loss: Tensor | None = None
    # Unweighted mean text CE over critical-tagged tokens only (diagnostic).
    critical_text_loss: Tensor | None = None
    critical_count: int = 0
    # v8: content-only KL(base || model) on the text head at frames whose target
    # is a word piece (PAD/EPAD excluded from the target set AND the vocabulary),
    # so it borrows the base model's word choice/fluency without touching timing.
    content_kl: Tensor | None = None
    content_kl_count: int = 0


def _validate_weight(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite, non-negative number")
    return value


def _shared_mask(
    value: Tensor | None,
    *,
    name: str,
    batch_size: int,
    time_steps: int,
    device: torch.device,
) -> Tensor | None:
    if value is None:
        return None
    if not isinstance(value, Tensor):
        value = torch.as_tensor(value)
    if value.ndim == 2 and tuple(value.shape) == (batch_size, time_steps):
        value = value.unsqueeze(1)
    if value.ndim != 3 or tuple(value.shape) != (batch_size, 1, time_steps):
        raise ValueError(
            f"{name} must have shape [batch, time] or [batch, 1, time]; "
            f"got {tuple(value.shape)}"
        )
    return value.to(device=device, dtype=torch.bool)


def _validate_logits_and_mask(
    logits: Tensor,
    mask: Tensor,
    *,
    name: str,
    batch_size: int,
    channels: int,
    time_steps: int,
) -> None:
    if logits.ndim != 4 or tuple(logits.shape[:3]) != (
        batch_size,
        channels,
        time_steps,
    ):
        raise ValueError(
            f"{name} logits must have shape "
            f"[{batch_size}, {channels}, {time_steps}, vocab]; "
            f"got {tuple(logits.shape)}"
        )
    if logits.shape[-1] < 1:
        raise ValueError(f"{name} logits must have a non-empty vocabulary")
    if tuple(mask.shape) != (batch_size, channels, time_steps):
        raise ValueError(
            f"{name} mask must have shape [{batch_size}, {channels}, {time_steps}]; "
            f"got {tuple(mask.shape)}"
        )
    if mask.device != logits.device:
        raise ValueError(f"{name} logits and mask must be on the same device")


def _padding_mask(targets: Tensor, pad_token_id: int | Sequence[int]) -> Tensor:
    """True where the target is any of the text padding IDs (PAD, EPAD)."""
    ids = (pad_token_id,) if isinstance(pad_token_id, int) else tuple(pad_token_id)
    mask = torch.zeros_like(targets, dtype=torch.bool)
    for token_id in ids:
        mask |= targets == int(token_id)
    return mask


def _cross_entropy_for_positions(
    logits: Tensor,
    targets: Tensor,
    valid: Tensor,
    *,
    name: str,
    padding_weight: float | None = None,
    pad_token_id: int | Sequence[int] = 3,
) -> tuple[Tensor, int]:
    # Index first: intentionally-NaN logits at invalid delayed/padded positions
    # must never enter cross_entropy, finite checks, or any reduction.
    selected_logits = logits[valid]
    selected_targets = targets[valid]
    count = int(selected_targets.numel())
    if count == 0:
        raise ValueError(f"{name} has no valid targets; refusing an empty loss")
    if selected_targets.dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise TypeError(f"{name} targets must have an integer dtype")

    vocab_size = logits.shape[-1]
    invalid_targets = (selected_targets < 0) | (selected_targets >= vocab_size)
    if torch.any(invalid_targets):
        bad = int(selected_targets[invalid_targets][0].item())
        raise ValueError(
            f"{name} has active target ID {bad} outside valid range "
            f"[0, {vocab_size})"
        )
    if not torch.isfinite(selected_logits).all():
        raise ValueError(f"{name} has non-finite logits at valid target positions")

    # Accumulate CE in FP32 even when the forward pass ran in BF16/FP16.
    per_position = F.cross_entropy(
        selected_logits.float(), selected_targets.to(dtype=torch.long), reduction="none"
    )
    if not torch.isfinite(per_position).all():
        raise FloatingPointError(f"{name} cross-entropy produced a non-finite loss")

    if padding_weight is None:
        loss = per_position.mean()
    else:
        token_weights = torch.where(
            _padding_mask(selected_targets, pad_token_id),
            per_position.new_tensor(padding_weight),
            per_position.new_tensor(1.0),
        )
        weight_sum = token_weights.sum()
        if weight_sum.item() <= 0:
            raise ValueError(
                f"{name} has no positive effective weight "
                f"(all valid targets are zero-weight padding)"
            )
        loss = (per_position * token_weights).sum() / weight_sum

    if not torch.isfinite(loss):
        raise FloatingPointError(f"{name} loss is non-finite")
    return loss, count


def _weighted_text_losses(
    logits: Tensor,
    targets: Tensor,
    valid: Tensor,
    *,
    padding_weight: float | None,
    pad_token_id: int | Sequence[int],
    token_weights: Tensor | None,
    critical_mask: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor | None, int, int]:
    """Return (weighted, native, critical, count, critical_count) text CE.

    weighted = sum(m*w*CE)/sum(m*w) with w = pad_weight * token_weight;
    native is the same with token_weight = 1, i.e. the existing objective.
    """
    selected_logits = logits[valid]
    selected_targets = targets[valid]
    count = int(selected_targets.numel())
    if count == 0:
        raise ValueError("text has no valid targets; refusing an empty loss")
    vocab_size = logits.shape[-1]
    if torch.any((selected_targets < 0) | (selected_targets >= vocab_size)):
        raise ValueError(f"text has an active target ID outside [0, {vocab_size})")
    if not torch.isfinite(selected_logits).all():
        raise ValueError("text has non-finite logits at valid target positions")
    per_position = F.cross_entropy(
        selected_logits.float(), selected_targets.to(dtype=torch.long), reduction="none"
    )
    if not torch.isfinite(per_position).all():
        raise FloatingPointError("text cross-entropy produced a non-finite loss")
    base = (
        torch.ones_like(per_position)
        if padding_weight is None
        else torch.where(
            _padding_mask(selected_targets, pad_token_id),
            per_position.new_tensor(padding_weight),
            per_position.new_tensor(1.0),
        )
    )
    if base.sum().item() <= 0:
        raise ValueError("text has no positive effective weight")
    native = (per_position * base).sum() / base.sum()
    if token_weights is None:
        weighted = native
    else:
        weights = base * token_weights[valid].to(per_position)
        if not torch.isfinite(weights).all() or torch.any(weights < 0):
            raise ValueError("text token weights must be finite and non-negative")
        weighted = (per_position * weights).sum() / weights.sum()
    critical = None
    critical_count = 0
    if critical_mask is not None:
        selected_critical = critical_mask[valid].to(dtype=torch.bool)
        critical_count = int(selected_critical.sum().item())
        if critical_count:
            critical = per_position[selected_critical].mean()
    return weighted, native, critical, count, critical_count


def content_kl_divergence(
    student_logits: Tensor,
    reference_logits: Tensor,
    targets: Tensor,
    valid: Tensor,
    *,
    exclude_ids: Sequence[int] = (0, 3),
    temperature: float = 1.0,
) -> tuple[Tensor | None, int]:
    """Mean KL(reference || student) over word-piece frames, PAD/EPAD removed.

    Positions: ``valid`` and the target is not one of ``exclude_ids`` (a word is
    being said here). Vocabulary: ``exclude_ids`` are masked out of BOTH
    distributions and the rest renormalised, so the term says nothing about
    *when* to speak (PAD vs word), only *which* word, keeping the latency the
    model learned. Returns (None, 0) when there are no such frames.
    """
    if tuple(student_logits.shape) != tuple(reference_logits.shape):
        raise ValueError("reference logits must match the student text logits")
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("content KL temperature must be positive")
    positions = valid & ~_padding_mask(targets, tuple(exclude_ids))
    count = int(positions.sum().item())
    if count == 0:
        return None, 0
    student = student_logits[positions].float() / temperature
    reference = reference_logits[positions].detach().float() / temperature
    vocab = student.shape[-1]
    keep = torch.ones(vocab, dtype=torch.bool, device=student.device)
    for token_id in exclude_ids:
        if 0 <= int(token_id) < vocab:
            keep[int(token_id)] = False
    student = student[:, keep]
    reference = reference[:, keep]
    if not (torch.isfinite(student).all() and torch.isfinite(reference).all()):
        raise ValueError("content KL got non-finite logits at word-piece frames")
    ref_logp = F.log_softmax(reference, dim=-1)
    kl = F.kl_div(F.log_softmax(student, dim=-1), ref_logp, log_target=True,
                  reduction="none").sum(-1)
    loss = kl.mean() * (temperature ** 2)
    if not torch.isfinite(loss):
        raise FloatingPointError("content KL is non-finite")
    return loss, count


def compute_training_loss(
    output: Any,
    tokens: Tensor,
    *,
    text_weight: float = 1.0,
    audio_weight: float = 1.0,
    codebook_weights: Sequence[float] | None = None,
    text_padding_weight: float | None = None,
    length_mask: Tensor | None = None,
    structural_mask: Tensor | None = None,
    zero_token_id: int = -1,
    pad_token_id: int | Sequence[int] = 3,
    text_token_weights: Tensor | None = None,
    text_critical_mask: Tensor | None = None,
    reference_text_logits: Tensor | None = None,
    content_kl_weight: float = 0.0,
    content_kl_temperature: float = 1.0,
) -> LossResult:
    """Compute weighted CE for text and the 16 supervised audio codebooks.

    Args:
        output: An LMOutput-like object with ``logits``, ``mask``,
            ``text_logits``, and ``text_mask`` attributes. No Moshi import is
            required.
        tokens: Input targets with shape ``[B, 33, T]``. Channel 0 is text,
            channels 1:17 are the supervised audio targets, and channels 17:33
            are deliberately ignored.
        text_weight: Multiplier for the mean text CE.
        audio_weight: Multiplier for the weighted mean of the 16 codebook CEs.
        codebook_weights: Per-codebook CE multipliers in channel order.
            Defaults to 1/16 each, so the audio contribution is the mean of
            the 16 codebook losses.
        text_padding_weight: Optional relative weight for text PAD targets
            (token ID 3). ``None`` gives PAD the ordinary weight of 1.
        length_mask: Optional shared boolean mask of shape ``[B, T]`` or
            ``[B, 1, T]``, ANDed with the model masks.
        structural_mask: Optional shared boolean mask of shape ``[B, T]`` or
            ``[B, 1, T]``, ANDed with the model masks.
        zero_token_id: Target ID treated as the model's invalid/zero token.
            Defaults to -1.
        pad_token_id: Text padding token ID(s) that ``text_padding_weight``
            applies to. Kyutai's moshi-finetune down-weights both PAD (3) and
            EPAD (0); pass ``(3, 0)`` to match it.
        text_token_weights: Optional ``[B, T]`` per-frame multipliers for the
            text CE (critical-token weighting). ``None`` is the native loss.
        text_critical_mask: Optional ``[B, T]`` mask of critical-tagged text
            frames, used only to log their unweighted CE.

    Returns:
        A ``LossResult`` whose loss tensors retain gradients.
    """
    if not isinstance(tokens, Tensor) or tokens.ndim != 3 or tokens.shape[1] != 33:
        shape = tuple(tokens.shape) if isinstance(tokens, Tensor) else type(tokens).__name__
        raise ValueError(f"tokens must have shape [batch, 33, time]; got {shape}")
    batch_size, _, time_steps = tokens.shape
    if time_steps < 1:
        raise ValueError("tokens must contain at least one time step")

    text_logits = output.text_logits
    audio_logits = output.logits
    text_model_mask = output.text_mask
    audio_model_mask = output.mask
    _validate_logits_and_mask(
        text_logits,
        text_model_mask,
        name="text",
        batch_size=batch_size,
        channels=1,
        time_steps=time_steps,
    )
    _validate_logits_and_mask(
        audio_logits,
        audio_model_mask,
        name="audio",
        batch_size=batch_size,
        channels=16,
        time_steps=time_steps,
    )
    if tokens.device != text_logits.device or tokens.device != audio_logits.device:
        raise ValueError("tokens and all supervised logits must be on the same device")

    text_weight = _validate_weight("text_weight", text_weight)
    audio_weight = _validate_weight("audio_weight", audio_weight)
    if codebook_weights is None:
        codebook_weights = (1.0 / 16.0,) * 16
    if len(codebook_weights) != 16:
        raise ValueError("codebook_weights must contain exactly 16 values")
    codebook_weights = tuple(
        _validate_weight(f"codebook_weights[{index}]", weight)
        for index, weight in enumerate(codebook_weights)
    )
    if text_padding_weight is not None:
        text_padding_weight = _validate_weight(
            "text_padding_weight", text_padding_weight
        )

    external_masks = [
        mask
        for mask in (
            _shared_mask(
                length_mask,
                name="length_mask",
                batch_size=batch_size,
                time_steps=time_steps,
                device=text_logits.device,
            ),
            _shared_mask(
                structural_mask,
                name="structural_mask",
                batch_size=batch_size,
                time_steps=time_steps,
                device=text_logits.device,
            ),
        )
        if mask is not None
    ]
    shared_valid = torch.ones(
        (batch_size, 1, time_steps), dtype=torch.bool, device=text_logits.device
    )
    for mask in external_masks:
        shared_valid &= mask

    text_targets = tokens[:, 0, :]
    audio_targets = tokens[:, 1:17, :]
    text_valid = text_model_mask[:, 0, :].to(dtype=torch.bool) & shared_valid[:, 0, :]
    text_valid &= text_targets != zero_token_id
    audio_valid = audio_model_mask.to(dtype=torch.bool) & shared_valid
    audio_valid &= audio_targets != zero_token_id

    for name, extra in (("text_token_weights", text_token_weights), ("text_critical_mask", text_critical_mask)):
        if extra is not None and tuple(extra.shape) != (batch_size, time_steps):
            raise ValueError(f"{name} must have shape [batch, time]; got {tuple(extra.shape)}")
    if text_token_weights is None and text_critical_mask is None:
        text_loss, text_count = _cross_entropy_for_positions(
            text_logits[:, 0, :, :],
            text_targets,
            text_valid,
            name="text",
            padding_weight=text_padding_weight,
            pad_token_id=pad_token_id,
        )
        native_text_loss, critical_text_loss, critical_count = text_loss, None, 0
    else:
        (
            text_loss,
            native_text_loss,
            critical_text_loss,
            text_count,
            critical_count,
        ) = _weighted_text_losses(
            text_logits[:, 0, :, :],
            text_targets,
            text_valid,
            padding_weight=text_padding_weight,
            pad_token_id=pad_token_id,
            token_weights=(
                text_token_weights.to(text_logits.device) if text_token_weights is not None else None
            ),
            critical_mask=(
                text_critical_mask.to(text_logits.device) if text_critical_mask is not None else None
            ),
        )

    codebook_losses: list[Tensor] = []
    codebook_counts: list[int] = []
    for index in range(16):
        loss, count = _cross_entropy_for_positions(
            audio_logits[:, index, :, :],
            audio_targets[:, index, :],
            audio_valid[:, index, :],
            name=f"audio codebook {index}",
        )
        codebook_losses.append(loss)
        codebook_counts.append(count)

    audio_loss = torch.stack(codebook_losses).mean()
    weighted_audio = audio_weight * sum(
        weight * loss for weight, loss in zip(codebook_weights, codebook_losses)
    )
    total = text_weight * text_loss + weighted_audio
    native_total = (
        total if native_text_loss is text_loss else text_weight * native_text_loss + weighted_audio
    )
    content_kl_weight = _validate_weight("content_kl_weight", content_kl_weight)
    content_kl, content_kl_count = None, 0
    if reference_text_logits is not None:
        if tuple(reference_text_logits.shape) != tuple(text_logits.shape):
            raise ValueError(
                f"reference_text_logits must have shape {tuple(text_logits.shape)}; "
                f"got {tuple(reference_text_logits.shape)}"
            )
        ids = (pad_token_id,) if isinstance(pad_token_id, int) else tuple(pad_token_id)
        content_kl, content_kl_count = content_kl_divergence(
            text_logits[:, 0, :, :],
            reference_text_logits[:, 0, :, :].to(text_logits.device),
            text_targets,
            text_valid,
            exclude_ids=tuple(set(ids) | {0, 3}),
            temperature=content_kl_temperature,
        )
        if content_kl is not None and content_kl_weight > 0:
            total = total + content_kl_weight * content_kl
    elif content_kl_weight > 0:
        raise ValueError("content_kl_weight > 0 needs reference_text_logits")
    if not torch.isfinite(audio_loss) or not torch.isfinite(total):
        raise FloatingPointError("combined loss is non-finite")

    return LossResult(
        total=total,
        text_loss=text_loss,
        audio_loss=audio_loss,
        codebook_losses=tuple(codebook_losses),
        text_count=text_count,
        codebook_counts=tuple(codebook_counts),
        native_total=native_total,
        native_text_loss=native_text_loss,
        critical_text_loss=critical_text_loss,
        critical_count=critical_count,
        content_kl=content_kl,
        content_kl_count=content_kl_count,
    )
