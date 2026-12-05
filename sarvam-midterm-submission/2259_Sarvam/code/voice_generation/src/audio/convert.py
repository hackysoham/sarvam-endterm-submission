"""Audio conversion: any format -> mono 16-bit PCM 24 kHz WAV via imageio-ffmpeg."""
from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Tuple

import numpy as np
import soundfile as sf
import imageio_ffmpeg


class AudioError(RuntimeError):
    """Raised when audio conversion or processing fails."""
    pass


def get_ffmpeg_path() -> str:
    """Return path to imageio-ffmpeg binary, avoiding system dependency."""
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    if not exe or not Path(exe).exists():
        raise AudioError("Bundled imageio-ffmpeg executable not found.")
    return exe


def get_duration(path: str | Path) -> float:
    """Measure duration from file using soundfile if possible, or convert to read."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    try:
        info = sf.info(str(path))
        return float(info.frames / info.samplerate)
    except Exception:
        # Fallback for formats sf doesn't read natively (e.g. .m4a): convert briefly
        exe = get_ffmpeg_path()
        cmd = [exe, "-i", str(path), "-vn", "-f", "null", "-"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        # Parse duration from ffmpeg stderr
        for line in r.stderr.splitlines():
            if "Duration:" in line:
                part = line.split("Duration:")[1].split(",")[0].strip()
                h, m, s = part.split(":")
                return float(h) * 3600 + float(m) * 60 + float(s)
        raise AudioError(f"Could not determine duration for {path}")


_TRIM_FILTER = (
    "silenceremove=start_periods=1:start_duration=0:start_threshold=-45dB,areverse,"
    "silenceremove=start_periods=1:start_duration=0:start_threshold=-45dB,areverse"
)


def prepare_wav(
    in_path: str | Path,
    out_path: str | Path,
    sr: int = 24000,
    trim: bool = True,
    loudnorm: bool = True,
    max_sec: float | None = None,
    pad_end: float = 0.0,
) -> float:
    """Convert any audio format to mono 16-bit WAV at sr Hz."""
    exe = get_ffmpeg_path()
    chain = []
    if trim:
        chain.append(_TRIM_FILTER)
    if loudnorm:
        chain.append("loudnorm=I=-23:LRA=7:TP=-2")
    if pad_end and pad_end > 0:
        chain.append(f"apad=pad_dur={pad_end}")

    cmd = [exe, "-y", "-loglevel", "error", "-i", str(in_path), "-vn"]
    if chain:
        cmd += ["-af", ",".join(chain)]
    cmd += ["-ac", "1", "-ar", str(sr), "-sample_fmt", "s16"]
    if max_sec:
        cmd += ["-t", str(max_sec)]

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cmd.append(str(out_p))

    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise AudioError(f"ffmpeg failed on {in_path}: {r.stderr.strip()}")

    info = sf.info(str(out_p))
    return float(info.frames / info.samplerate)


def read_audio(path: str | Path) -> Tuple[np.ndarray, int]:
    """Read audio into mono float32 array and return (y, sr)."""
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    return y, sr


def write_wav16(path: str | Path, y: np.ndarray, sr: int = 24000) -> None:
    """Save 1D float array as mono 16-bit PCM WAV at sr Hz."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    y_arr = np.asarray(y, dtype=np.float32)
    y_clipped = np.clip(y_arr, -1.0, 1.0, out=y_arr if y_arr.flags.writeable else None)
    sf.write(str(path), y_clipped, sr, subtype="PCM_16")


def resample(y: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Resample 1D audio array from sr_in to sr_out."""
    if sr_in == sr_out:
        return np.asarray(y, dtype=np.float32)
    from scipy.signal import resample_poly
    g = math.gcd(int(sr_in), int(sr_out))
    return resample_poly(np.asarray(y, dtype=np.float32), int(sr_out) // g, int(sr_in) // g).astype(np.float32)
