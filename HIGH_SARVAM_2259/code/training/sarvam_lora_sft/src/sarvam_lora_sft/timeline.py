"""Shared 80 ms timeline helpers for teacher-forced Hibiki-Zero streams.

Provenance: Mimi/Moshi and the Hibiki-Zero config use a 12.5 Hz frame clock.
Moshi paper §3.4.4 is the closest published word/text packing recipe, but it is
not evidence that this implementation reproduces Hibiki-Zero's private SFT
packer. Source-EOS placement below follows the explicit project requirement,
not an inferred upstream training convention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class FrameClock:
    """A sample/frame clock, defaulting to 24 kHz Mimi frames of 80 ms."""

    sample_rate: int = 24_000
    frame_rate: float = 12.5
    frame_samples: int = 1_920

    def __post_init__(self) -> None:
        if self.sample_rate <= 0 or self.frame_rate <= 0 or self.frame_samples <= 0:
            raise ValueError("sample_rate, frame_rate and frame_samples must be positive")
        expected = self.sample_rate / self.frame_rate
        if not math.isclose(expected, self.frame_samples, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(
                "frame_samples must equal sample_rate / frame_rate "
                f"({self.sample_rate} / {self.frame_rate} = {expected})"
            )

    def frames_for_samples(self, sample_count: int) -> int:
        """Return the number of codec frames covering a non-empty waveform."""
        if isinstance(sample_count, bool) or not isinstance(sample_count, int):
            raise TypeError("sample_count must be an integer")
        if sample_count <= 0:
            raise ValueError("waveform must contain at least one sample")
        return (sample_count + self.frame_samples - 1) // self.frame_samples

    def frames_for_duration_ceil(self, duration_seconds: float) -> int:
        """Quantize a duration upward; used for source-EOS placement."""
        duration = _finite_nonnegative(duration_seconds, "duration_seconds")
        return math.ceil(duration * self.frame_rate)


def source_eos_frame(
    source_valid_duration_seconds: float,
    total_frames: int,
    clock: FrameClock = FrameClock(),
) -> int:
    """Return ``min(ceil(duration * frame_rate), total_frames - 1)``."""
    if isinstance(total_frames, bool) or not isinstance(total_frames, int):
        raise TypeError("total_frames must be an integer")
    if total_frames < 1:
        raise ValueError("total_frames must be at least one")
    return min(
        clock.frames_for_duration_ceil(source_valid_duration_seconds),
        total_frames - 1,
    )


def _finite_nonnegative(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return result
