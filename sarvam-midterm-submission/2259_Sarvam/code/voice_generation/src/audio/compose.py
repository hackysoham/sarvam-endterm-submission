"""Join consecutive clips of one speaker into 10-55 s sessions with digital silence."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .convert import read_audio, resample, write_wav16


@dataclass
class SentenceSegment:
    hi_text: str
    hi_start: float
    hi_end: float
    en_text: str = ""
    en_alt: list[str] = field(default_factory=list)


@dataclass
class ComposedSession:
    id: str
    speaker_id: str
    audio_path: str
    duration: float
    sentences: list[SentenceSegment]
    source: dict[str, Any]
    pipeline: dict[str, Any]
    raw_audio: np.ndarray | None = None


def _clip_samples(clip: dict[str, Any], sample_rate: int) -> int:
    """Real length of a clip in samples (what ends up in the WAV), not its rounded duration field."""
    if "y" in clip:
        return len(clip["y"])
    raw_p = clip.get("audio_path") or clip.get("audio")
    if isinstance(raw_p, (str, Path)) and Path(raw_p).exists():
        info = sf.info(str(raw_p))
        return info.frames if info.samplerate == sample_rate else round(info.frames * sample_rate / info.samplerate)
    return round(max(0.0, float(clip.get("duration") or 0.0)) * sample_rate)


def compose_sessions(
    single_clips: list[dict[str, Any]],
    out_audio_dir: str | Path,
    gap_ms: int = 350,
    min_sec: float = 10.0,
    max_sec: float = 30.0,
    hard_max_sec: float = 60.0,
    sample_rate: int = 24000,
    enforce_min_sec: bool = False,
    id_tag: str = "",
) -> list[dict[str, Any]]:
    """Join consecutive clips of ONE speaker into 10-30s sessions (hard limit 60s) separated by digital silence.

    Produces exact sentence offsets (hi_start, hi_end). Never crossfades.
    Uses lookahead packing to avoid runt sessions (< min_sec), both at the end of a speaker's clips
    and in the middle (a short clip followed by long ones). Packing is done in exact sample counts,
    so a session can never exceed hard_max_sec through rounding.
    id_tag (e.g. a shard tag "s1of4") keeps session ids unique when shards are composed separately.
    """
    out_dir = Path(out_audio_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Group clips by speaker preserving sequence
    speaker_groups: dict[str, list[dict[str, Any]]] = {}
    for clip in single_clips:
        voice = (clip.get("source") or {}).get("voice") or "unknown"
        sp = clip.get("speaker_id") or str(voice).split("_")[0]
        speaker_groups.setdefault(sp, []).append(clip)

    gap_samples = int(sample_rate * (gap_ms / 1000.0))
    silence = np.zeros(gap_samples, dtype=np.float32)
    min_s = int(round(min_sec * sample_rate))
    max_s = int(round(max_sec * sample_rate))
    hard_s = int(round(hard_max_sec * sample_rate))

    final_records: list[dict[str, Any]] = []

    for sp_id, clips in speaker_groups.items():
        n = [_clip_samples(c, sample_rate) for c in clips]
        # suffix[i] = length of clips[i:] joined with gaps (0 when empty)
        suffix = [0] * (len(n) + 1)
        for i in range(len(n) - 1, -1, -1):
            suffix[i] = n[i] + (gap_samples + suffix[i + 1] if i + 1 < len(n) else 0)

        if suffix[0] < min_s and enforce_min_sec:
            continue

        session_idx = 1
        i = 0
        while i < len(clips):
            start, blen = i, n[i]
            i += 1
            while i < len(clips):
                nxt = blen + gap_samples + n[i]
                if nxt <= max_s:
                    blen, i = nxt, i + 1
                    continue
                if suffix[i] < min_s:
                    # The rest would be a runt: absorb all of it, or at least the next clip, within hard max.
                    if blen + gap_samples + suffix[i] <= hard_s:
                        blen, i = blen + gap_samples + suffix[i], len(clips)
                    elif nxt <= hard_s:
                        blen, i = nxt, i + 1
                    break
                if blen < min_s and nxt <= hard_s:
                    # This batch itself would be a runt (e.g. 5 s followed by 28 s clips): extend it.
                    blen, i = nxt, i + 1
                    continue
                break

            final_records.append(
                _build_session(clips[start:i], sp_id, session_idx, out_dir, silence, gap_ms, sample_rate, id_tag)
            )
            session_idx += 1

    return final_records


def _build_session(
    clips: list[dict[str, Any]],
    speaker_id: str,
    session_idx: int,
    out_dir: Path,
    silence: np.ndarray,
    gap_ms: int,
    sample_rate: int,
    id_tag: str = "",
) -> dict[str, Any]:
    tag = f"{id_tag}-" if id_tag else ""
    session_id = f"ses-{speaker_id}-{tag}{session_idx:04d}"
    rel_audio = f"audio/{session_id}.wav"
    out_path = out_dir / f"{session_id}.wav"

    audio_parts: list[np.ndarray] = []
    sentence_records: list[dict[str, Any]] = []
    pipeline_parts: list[dict[str, Any]] = []

    current_samples = 0

    for i, clip in enumerate(clips):
        raw_p = clip.get("audio_path") or clip.get("audio")
        if isinstance(raw_p, (str, Path)) and Path(raw_p).exists():
            y, sr = read_audio(raw_p)
            if sr != sample_rate:
                y = resample(y, sr, sample_rate)
        elif "y" in clip:
            y = np.asarray(clip["y"], dtype=np.float32)
        else:
            raise FileNotFoundError(f"Cannot load audio for clip {clip.get('id')}")

        if i > 0:
            audio_parts.append(silence)
            current_samples += len(silence)

        start_t = round(current_samples / sample_rate, 3)
        current_samples += len(y)
        end_t = round(current_samples / sample_rate, 3)

        audio_parts.append(y)

        # Sentences metadata (preserving any pre-existing translation)
        sent_meta = clip.get("sentences", [{}])[0] if clip.get("sentences") else {}
        hi_text = clip.get("hi_text") or sent_meta.get("hi_text", "")
        sentence_records.append({
            "hi_text": hi_text,
            "hi_start": start_t,
            "hi_end": end_t,
            "en_text": sent_meta.get("en_text", ""),
            "en_alt": list(sent_meta.get("en_alt", [])),
        })

        pipeline_parts.append({
            "id": clip.get("id"),
            "start": start_t,
            "end": end_t,
            "seed": clip.get("pipeline", {}).get("seed", 0),
        })

    full_audio = np.concatenate(audio_parts) if audio_parts else np.zeros(0, dtype=np.float32)
    write_wav16(out_path, full_audio, sr=sample_rate)
    total_dur = round(len(full_audio) / sample_rate, 3)

    first_clip_src = clips[0].get("source", {})
    cers = [c.get("pipeline", {}).get("cer") for c in clips if c.get("pipeline", {}).get("cer") is not None]
    wers = [c.get("pipeline", {}).get("wer") for c in clips if c.get("pipeline", {}).get("wer") is not None]
    rates = [c.get("pipeline", {}).get("speaking_rate_ratio") for c in clips if c.get("pipeline", {}).get("speaking_rate_ratio") is not None]
    sims = [c.get("pipeline", {}).get("speaker_similarity") for c in clips if c.get("pipeline", {}).get("speaker_similarity") is not None]
    gen_secs = [c.get("pipeline", {}).get("gen_sec") for c in clips if c.get("pipeline", {}).get("gen_sec") is not None]
    attempts_list = [c.get("pipeline", {}).get("attempt", 1) for c in clips]

    avg_cer = round(float(np.mean(cers)), 4) if cers else None
    avg_wer = round(float(np.mean(wers)), 4) if wers else None
    avg_rate = round(float(np.mean(rates)), 4) if rates else None
    avg_sim = round(float(np.mean(sims)), 4) if sims else None
    tot_gen = round(float(np.sum(gen_secs)), 3) if gen_secs else None
    tot_attempts = int(np.sum(attempts_list)) if attempts_list else 1

    return {
        "id": session_id,
        "audio": rel_audio,
        "duration": total_dur,
        "speaker_id": speaker_id,
        "source": {
            "corpus": first_clip_src.get("corpus", "synthetic-llm"),
            "source_file": rel_audio,
            "start": 0.0,
            "end": total_dur,
            "synthetic": True,
            "model": first_clip_src.get("model", "omnivoice:k2-fsa/OmniVoice"),
            "voice": first_clip_src.get("voice", clips[0].get("id")),
        },
        "sentences": sentence_records,
        "hi_words": [],
        "translation_method": "",
        "pipeline": {
            "gap_ms": gap_ms,
            "parts": pipeline_parts,
            "cer": avg_cer,
            "wer": avg_wer,
            "speaking_rate_ratio": avg_rate,
            "speaker_similarity": avg_sim,
            "gen_sec": tot_gen,
            "attempts": tot_attempts,
            "status": "PASS",
        },
    }
