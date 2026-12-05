from __future__ import annotations

import shutil
import struct
import subprocess
import wave
from pathlib import Path

import pytest

from src.preprocessing import TARGET_SR, preprocess


def _make_wav(path: Path, sr: int = 44100, channels: int = 2, duration_s: float = 0.5) -> Path:
    """Create a minimal valid WAV file."""
    n_frames = int(sr * duration_s)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{n_frames * channels}h", *([0] * (n_frames * channels))))
    return path


def test_preprocess_converts_to_target(tmp_path: Path) -> None:
    src = _make_wav(tmp_path / "stereo_44k.wav", sr=44100, channels=2)
    dst = tmp_path / "out" / "mono_24k.wav"

    result = preprocess(src, dst)

    assert result.exists()
    with wave.open(str(result), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == TARGET_SR
        assert wf.getsampwidth() == 2


def test_preprocess_skips_if_already_correct(tmp_path: Path) -> None:
    src = _make_wav(tmp_path / "input.wav", sr=44100, channels=2)
    dst = tmp_path / "out" / "output.wav"

    preprocess(src, dst)
    mtime_first = dst.stat().st_mtime

    preprocess(src, dst)
    assert dst.stat().st_mtime == mtime_first


def test_preprocess_empty_audio_raises(tmp_path: Path) -> None:
    src = tmp_path / "empty.wav"
    src.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(src), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"")

    with pytest.raises(ValueError, match="Empty audio"):
        preprocess(src, tmp_path / "out" / "empty.wav")


def test_preprocess_mp4_and_mpeg_conversion(tmp_path: Path) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        pytest.skip("ffmpeg not available")

    wav_src = _make_wav(tmp_path / "sample.wav", sr=24000, channels=1, duration_s=1.0)

    # Create .mp4
    mp4_src = tmp_path / "sample.mp4"
    subprocess.run(
        [ffmpeg_bin, "-y", "-i", str(wav_src), "-c:a", "aac", str(mp4_src)],
        capture_output=True, check=True,
    )
    mp4_dst = tmp_path / "out_mp4.wav"
    res_mp4 = preprocess(mp4_src, mp4_dst)
    assert res_mp4.exists()
    with wave.open(str(res_mp4), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == TARGET_SR
        assert wf.getsampwidth() == 2

    # Create .mpeg
    mpeg_src = tmp_path / "sample.mpeg"
    subprocess.run(
        [ffmpeg_bin, "-y", "-i", str(wav_src), "-c:a", "mp2", str(mpeg_src)],
        capture_output=True, check=True,
    )
    mpeg_dst = tmp_path / "out_mpeg.wav"
    res_mpeg = preprocess(mpeg_src, mpeg_dst)
    assert res_mpeg.exists()
    with wave.open(str(res_mpeg), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == TARGET_SR
        assert wf.getsampwidth() == 2
