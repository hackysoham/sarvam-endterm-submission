from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

log = logging.getLogger(__name__)

class AudioLoadError(RuntimeError):
    """Raised when an audio file cannot be read or is empty/corrupted.

    The aligner catches this and returns an explicit ``failed`` Alignment
    instead of silently inventing a timeline.
    """

TARGET_SR = 24_000
TARGET_CHANNELS = 1
TARGET_SUBTYPE = "PCM_16"


def downmix_to_mono(data: np.ndarray) -> np.ndarray:
    """Downmix multi-channel audio to mono with phase-cancellation and unbalanced-channel protection."""
    if data.ndim == 1:
        return data
    if data.shape[1] == 1:
        return data[:, 0]

    L = data[:, 0]
    R = data[:, 1]
    rms_l = float(np.sqrt(np.mean(L ** 2)))
    rms_r = float(np.sqrt(np.mean(R ** 2)))

    # If one channel is virtually silent, use the active channel directly
    if rms_l > 1e-6 and rms_r < 0.1 * rms_l:
        return L
    if rms_r > 1e-6 and rms_l < 0.1 * rms_r:
        return R

    # Detect anti-phase stereo (correlation < -0.5) to avoid cancellation
    norm = np.linalg.norm(L) * np.linalg.norm(R)
    corr = float(np.dot(L, R) / norm) if norm > 1e-9 else 1.0
    if corr < -0.5:
        return (L - R) * 0.5
    return (L + R) * 0.5


def is_silence_or_empty(
    wav: torch.Tensor,
    min_rms_db: float = -45.0,
    min_dur_s: float = 0.2,
    sr: int = 16000,
) -> bool:
    """Return True if the audio is digital silence, below noise floor, or too short to contain speech."""
    if wav.numel() < int(min_dur_s * sr):
        return True
    rms = wav.pow(2).mean().sqrt()
    db = 20 * torch.log10(rms.clamp_min(1e-9))
    return bool(db < min_rms_db)

VIDEO_CONTAINER_EXTS = {
    ".mp4", ".mpeg", ".mpg", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".ts",
}


def _convert_with_ffmpeg(src: Path, dst: Path) -> bool:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin, "-y", "-v", "error", "-i", str(src),
        "-vn", "-acodec", "pcm_s16le", "-ar", str(TARGET_SR), "-ac", str(TARGET_CHANNELS),
        str(dst),
    ]
    res = subprocess.run(cmd, capture_output=True)
    return res.returncode == 0 and dst.exists() and dst.stat().st_size > 0


def _convert_with_av(src: Path, dst: Path) -> bool:
    try:
        import av
        import numpy as np

        container = av.open(str(src))
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if not audio_stream:
            return False

        resampler = av.AudioResampler(format="s16", layout="mono", rate=TARGET_SR)
        frames = []
        for packet in container.demux(audio_stream):
            for frame in packet.decode():
                resampled = resampler.resample(frame)
                frames.append(resampled.to_ndarray())

        if not frames:
            return False

        data = np.concatenate(frames, axis=1)
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst), data.T, TARGET_SR, subtype=TARGET_SUBTYPE)
        return True
    except Exception as e:
        log.debug("PyAV conversion failed: %s", e)
        return False


def preprocess(src: Path, dst: Path) -> Path:
    """Convert audio or video file to mono 16-bit PCM 24 kHz WAV. Skips if already conformant."""
    if dst.exists() and _is_target_format(dst):
        return dst

    if src.exists() and src.suffix.lower() == ".wav" and _is_target_format(src):
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        return dst

    # For video/container formats (MP4, MPEG, etc.), use FFmpeg or PyAV extraction
    ext = src.suffix.lower()
    if ext in VIDEO_CONTAINER_EXTS:
        if _convert_with_ffmpeg(src, dst) or _convert_with_av(src, dst):
            return dst

    # Standard audio decode via soundfile
    try:
        data, sr = sf.read(src, dtype="float32", always_2d=True)
    except Exception as err:
        # Fallback to FFmpeg/PyAV if soundfile cannot decode the format
        if _convert_with_ffmpeg(src, dst) or _convert_with_av(src, dst):
            return dst
        raise ValueError(f"Could not decode audio from {src}: {err}") from err

    if data.size == 0:
        raise ValueError(f"Empty audio: {src}")

    # Downmix to mono with phase & balance safety
    data = downmix_to_mono(data)

    # Resample
    if sr != TARGET_SR:
        tensor = torch.from_numpy(data).unsqueeze(0)
        tensor = AF.resample(tensor, sr, TARGET_SR)
        data = tensor.squeeze(0).numpy()

    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), data, TARGET_SR, subtype=TARGET_SUBTYPE)
    return dst


def get_duration(wav_path: Path) -> float:
    info = sf.info(str(wav_path))
    return round(info.frames / info.samplerate, 2)


def load_audio(wav_path: Path, target_sr: int) -> torch.Tensor:
    """Load WAV and resample to target_sr, returning a 1-D float tensor."""
    path = Path(wav_path)
    if not path.is_file():
        raise AudioLoadError(f"Audio file not found: {path}")
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception as exc:
        raise AudioLoadError(f"Failed to decode audio {path}: {exc}") from exc
    if data.size == 0:
        raise AudioLoadError(f"Audio file is empty: {path}")
    data = downmix_to_mono(data)

    tensor = torch.from_numpy(data)
    if sr != target_sr:
        tensor = AF.resample(tensor.unsqueeze(0), sr, target_sr).squeeze(0)
    return tensor


def _is_target_format(path: Path) -> bool:
    try:
        info = sf.info(str(path))
        return (
            info.samplerate == TARGET_SR
            and info.channels == TARGET_CHANNELS
            and info.subtype == TARGET_SUBTYPE
        )
    except Exception:
        return False
