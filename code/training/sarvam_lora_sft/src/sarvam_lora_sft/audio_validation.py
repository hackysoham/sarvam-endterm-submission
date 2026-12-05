"""Read-only audio checks for training-pair manifests.

Audio is decoded only for inspection. This module never resamples, downmixes,
trims, rewrites, or otherwise modifies source or target waveforms.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class AudioValidationConfig:
    """Exact audio expectations and clipping handling.

    ``clipping_policy="flag"`` records clipping as a warning while keeping the
    file usable. ``"reject"`` records it as an error. Other format mismatches
    are always errors; no corrective audio processing is attempted.
    """

    sample_rate: int = 24_000
    channels: int = 1
    subtype: str = "PCM_16"
    clipping_policy: Literal["flag", "reject"] = "flag"
    clipping_threshold: float = 0.999
    near_silence_peak_threshold: float = 1e-5

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if self.channels <= 0:
            raise ValueError("channels must be positive")
        if self.clipping_policy not in ("flag", "reject"):
            raise ValueError("clipping_policy must be 'flag' or 'reject'")
        if not 0 < self.clipping_threshold <= 1:
            raise ValueError("clipping_threshold must be in (0, 1]")
        if (
            not 0 <= self.near_silence_peak_threshold < self.clipping_threshold
        ):
            raise ValueError(
                "near_silence_peak_threshold must be non-negative and below "
                "clipping_threshold"
            )


@dataclass(frozen=True)
class AudioValidationResult:
    path: Path
    valid: bool
    sample_rate: int | None
    channels: int | None
    subtype: str | None
    frames: int | None
    sample_count: int | None
    duration_seconds: float | None
    finite: bool | None
    clipped_samples: int | None
    rms: float | None
    peak: float | None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def inspect_audio(
    path: str | Path,
    config: AudioValidationConfig = AudioValidationConfig(),
) -> AudioValidationResult:
    """Inspect one local audio file and return its actual measured properties.

    Duration is computed from decoded frame count and file sample rate, not
    guessed from a manifest value. Remote URI schemes are rejected to ensure
    this validator never initiates network access.
    """

    audio_path = Path(path)
    if _looks_remote(str(path)):
        return _failure(audio_path, "remote audio references are not fetched")
    if not audio_path.is_file():
        return _failure(audio_path, "audio file is missing")

    try:
        import soundfile as sf
    except ImportError:
        return _failure(audio_path, "soundfile is required to inspect audio")
    try:
        import numpy as np
    except ImportError:
        return _failure(audio_path, "numpy is required to inspect waveform samples")

    errors: list[str] = []
    warnings: list[str] = []
    try:
        info = sf.info(str(audio_path))
        # float64 preserves the decoded sample values for finite/clipping checks.
        # always_2d avoids silently treating mono and multichannel alike.
        waveform, sample_rate = sf.read(
            str(audio_path), dtype="float64", always_2d=True
        )
    except Exception as exc:  # libsndfile errors vary by format/platform
        return _failure(audio_path, f"could not read audio: {exc}")

    actual_channels = int(waveform.shape[1])
    frames = int(waveform.shape[0])
    sample_count = int(waveform.size)
    duration = frames / sample_rate if sample_rate else None
    finite = bool(np.isfinite(waveform).all())
    rms = float(np.sqrt(np.mean(np.square(waveform)))) if sample_count and finite else None
    peak = float(np.max(np.abs(waveform))) if sample_count and finite else None

    if frames == 0:
        errors.append("audio file is empty")
    if sample_rate != config.sample_rate:
        errors.append(
            f"sample rate is {sample_rate} Hz; expected exactly {config.sample_rate} Hz"
        )
    if actual_channels != config.channels:
        errors.append(
            f"audio has {actual_channels} channel(s); expected exactly {config.channels}"
        )
    if info.subtype != config.subtype:
        errors.append(
            f"subtype is {info.subtype}; expected exactly {config.subtype}"
        )
    if not finite:
        errors.append("waveform contains non-finite samples")
    if peak is not None and peak <= config.near_silence_peak_threshold:
        warnings.append(
            f"peak amplitude {peak:.6g} is at/below the configured near-silence "
            f"threshold {config.near_silence_peak_threshold:.6g}"
        )

    clipped_samples = int(np.count_nonzero(np.abs(waveform) >= config.clipping_threshold))
    if clipped_samples:
        message = (
            f"{clipped_samples} of {sample_count} sample(s) meet/exceed clipping "
            f"threshold {config.clipping_threshold} "
            f"(peak={peak!r}, rms={rms!r})"
        )
        if config.clipping_policy == "reject":
            errors.append(message)
        else:
            warnings.append(message)

    return AudioValidationResult(
        path=audio_path,
        valid=not errors,
        sample_rate=int(sample_rate),
        channels=actual_channels,
        subtype=info.subtype,
        frames=frames,
        sample_count=sample_count,
        duration_seconds=duration,
        finite=finite,
        clipped_samples=clipped_samples,
        rms=rms,
        peak=peak,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def _looks_remote(value: str) -> bool:
    return "://" in value


def _failure(path: Path, message: str) -> AudioValidationResult:
    return AudioValidationResult(
        path=path,
        valid=False,
        sample_rate=None,
        channels=None,
        subtype=None,
        frames=None,
        sample_count=None,
        duration_seconds=None,
        finite=None,
        clipped_samples=None,
        rms=None,
        peak=None,
        errors=(message,),
    )
