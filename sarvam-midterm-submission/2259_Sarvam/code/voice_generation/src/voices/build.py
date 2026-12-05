"""Build a large, diverse reference voice bank from the Lahaja dataset (build-bank)."""
from __future__ import annotations

import collections
import io
import re
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import soundfile as sf

from .bank import Reference, save_bank
from ..audio.convert import resample, write_wav16

_TAG_PATTERN = re.compile(r"\[.*?\]")
_INVALID_CHARS = re.compile(r"[A-Za-z0-9०-९\[\]()]")


def clean_transcript(text: str) -> str:
    """Strip bracketed tags and collapse extra whitespace."""
    t = _TAG_PATTERN.sub("", text)
    return re.sub(r"\s+", " ", t).strip()


def qualifies_for_bank(row: dict[str, Any]) -> tuple[bool, str]:
    """Check if a Lahaja clip qualifies for the reference voice bank."""
    scenario = str(row.get("scenario", "")).lower()
    if "extempore" not in scenario:
        return False, "not extempore"

    dur = float(row.get("duration") or 0.0)  # duration=None used to raise TypeError
    if not (5.0 <= dur <= 10.0):
        return False, f"duration {dur:.1f}s outside 5-10s"

    raw_verbatim = str(row.get("verbatim", ""))
    raw_text = str(row.get("text", ""))

    clean_verb = clean_transcript(raw_verbatim)
    clean_txt = clean_transcript(raw_text)

    if not clean_verb:
        return False, "empty verbatim transcript"

    if _INVALID_CHARS.search(clean_verb):
        return False, "contains Latin letters, digits, or brackets"

    if clean_verb != clean_txt:
        return False, "verbatim differs from normalized text"

    return True, clean_verb


def select_lahaja_bank(
    dataset_records: list[dict[str, Any]],
    target_speakers: int = 100,
    clips_per_speaker: int = 2,
) -> list[dict[str, Any]]:
    """Select clips round-robin over (gender, native_state) to build a balanced bank."""
    if target_speakers < 1 or clips_per_speaker < 1:
        raise ValueError(f"target_speakers and clips_per_speaker must be >= 1 (got {target_speakers}, {clips_per_speaker})")
    # Group eligible clips by speaker
    speaker_clips: dict[str, list[tuple[dict[str, Any], str]]] = collections.defaultdict(list)
    speaker_meta: dict[str, tuple[str, str]] = {}
    speaker_texts: dict[str, set[str]] = collections.defaultdict(set)

    for row in dataset_records:
        ok, clean_text = qualifies_for_bank(row)
        if not ok:
            continue
        sp_id = str(row.get("sp_id") or row.get("speaker_id") or "")
        if not sp_id:
            continue
        # Avoid duplicate text for the same speaker
        if clean_text in speaker_texts[sp_id]:
            continue
        speaker_texts[sp_id].add(clean_text)
        speaker_clips[sp_id].append((row, clean_text))
        gender = str(row.get("gender") or "Unknown").capitalize()
        state = str(row.get("native_state") or row.get("state") or "Unknown")
        speaker_meta[sp_id] = (gender, state)

    # Filter speakers with at least 1 clip
    valid_speakers = [sp for sp in speaker_clips if len(speaker_clips[sp]) >= 1]

    # Group speakers by (gender, state)
    group_map: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for sp in sorted(valid_speakers):
        g, s = speaker_meta[sp]
        group_map[(g, s)].append(sp)

    # Sort groups deterministically
    sorted_groups = sorted(group_map.keys())

    chosen_speakers: list[str] = []
    group_indices = {grp: 0 for grp in sorted_groups}

    while len(chosen_speakers) < target_speakers:
        added_in_round = 0
        for grp in sorted_groups:
            idx = group_indices[grp]
            speakers_in_grp = group_map[grp]
            if idx < len(speakers_in_grp):
                chosen_speakers.append(speakers_in_grp[idx])
                group_indices[grp] += 1
                added_in_round += 1
                if len(chosen_speakers) >= target_speakers:
                    break
        if added_in_round == 0:
            break  # Exhausted available speakers

    selected_records: list[dict[str, Any]] = []
    for sp in chosen_speakers:
        clips = speaker_clips[sp][:clips_per_speaker]
        for idx, (row, clean_text) in enumerate(clips, 1):
            selected_records.append({
                "row": row,
                "clean_text": clean_text,
                "sp_id": sp,
                "clip_idx": idx,
            })

    return selected_records


def build_bank_from_dataset(
    dataset_records: list[dict[str, Any]] | None = None,
    out_dir: str | Path = "data/bank",
    bank_csv: str | Path = "data/bank/bank.csv",
    target_speakers: int = 100,
    clips_per_speaker: int = 2,
    dry_run: bool = False,
    asr: Any = None,
) -> list[Reference]:
    """Download/load Lahaja, select balanced references, extract WAVs, and write bank CSV."""
    if dataset_records is None:
        from datasets import load_dataset, Audio
        ds = load_dataset("ai4bharat/Lahaja", split="test")
        if "audio_filepath" in ds.features:
            ds = ds.cast_column("audio_filepath", Audio(decode=False))
        if "audio" in ds.features:
            ds = ds.cast_column("audio", Audio(decode=False))
        dataset_records = [dict(row, source_dataset="ai4bharat/Lahaja") for row in ds]

        # Load IndicVoices if available or requested for higher diversity
        iv_path = Path("data/indicvoices_valid.parquet")
        if target_speakers > 115 or iv_path.exists():
            if iv_path.exists():
                import pandas as pd
                df_iv = pd.read_parquet(iv_path)
                iv_records = [dict(r.to_dict(), source_dataset="ai4bharat/IndicVoices") for _, r in df_iv.iterrows()]
                dataset_records.extend(iv_records)

    selected = select_lahaja_bank(
        dataset_records,
        target_speakers=target_speakers,
        clips_per_speaker=clips_per_speaker,
    )
    n_speakers = len({item["sp_id"] for item in selected})
    if n_speakers < target_speakers:
        print(f"Warning: only {n_speakers} speakers qualify (asked for {target_speakers}).")

    # Print summary
    counts: dict[tuple[str, str], int] = collections.defaultdict(int)
    unique_speakers = set()
    for item in selected:
        row = item["row"]
        g = str(row.get("gender") or "Unknown").capitalize()
        s = str(row.get("native_state") or row.get("state") or "Unknown")
        counts[(g, s)] += 1
        unique_speakers.add(item["sp_id"])

    print(f"\n--- Reference Voice Bank Selection Summary ---")
    print(f"Total Unique Speakers: {len(unique_speakers)}")
    print(f"Total Reference Clips: {len(selected)}")
    print(f"{'Gender':<12} | {'State':<20} | {'Clips':<6}")
    print("-" * 44)
    for (g, s), count in sorted(counts.items()):
        print(f"{g:<12} | {s:<20} | {count:<6}")
    print("-" * 44 + "\n")

    if dry_run:
        print("[dry-run] Bank selection preview complete. No files written.")
        return []

    out_dir = Path(out_dir)
    wavs_dir = out_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    refs: list[Reference] = []

    for item in selected:
        row = item["row"]
        sp_id = item["sp_id"]
        clip_idx = item["clip_idx"]
        ref_id = f"{sp_id}_{clip_idx}"
        clean_text = item["clean_text"]

        # Handle audio extraction
        audio_info = row.get("audio_filepath") or row.get("audio")
        if isinstance(audio_info, dict):
            if audio_info.get("bytes"):
                y, sr = sf.read(io.BytesIO(audio_info["bytes"]), dtype="float32")
            elif audio_info.get("path"):
                y, sr = sf.read(audio_info["path"], dtype="float32")
            elif "array" in audio_info:
                y = np.asarray(audio_info["array"], dtype=np.float32)
                sr = int(audio_info.get("sampling_rate", 24000))
            else:
                raise ValueError(f"No audio data in audio_info dict for speaker {sp_id}")
        elif isinstance(audio_info, str):
            y, sr = sf.read(audio_info, dtype="float32")
        else:
            raise ValueError(f"Unknown audio format in row for speaker {sp_id}")

        if y.ndim > 1:
            y = y.mean(axis=1)

        # Resample to 24 kHz if needed
        if sr != 24000:
            y = resample(y, sr, 24000)

        wav_path = wavs_dir / f"{ref_id}.wav"
        write_wav16(wav_path, y, sr=24000)
        dur = len(y) / 24000.0

        # Optional ASR check on reference transcript
        notes = []
        if asr is not None:
            from ..text.match import wer_cer
            asr_text = asr.transcribe(y, 24000)
            _, cer = wer_cer(clean_text, asr_text)
            if cer > 0.30:
                notes.append(f"CER against Whisper {cer:.2f} > 0.30 (review transcript)")

        ref = Reference(
            id=ref_id,
            speaker=sp_id,
            file=str(wav_path),
            text=clean_text,
            text_source="dataset",
            language="hi",
            gender=str(row.get("gender") or "").capitalize(),
            native_language=str(row.get("native_language") or "Hindi"),
            state=str(row.get("native_state") or row.get("state") or ""),
            district=str(row.get("native_district") or row.get("district") or ""),
            source=str(row.get("source_dataset") or "ai4bharat/Lahaja"),
            consent="CC-BY-4.0",
            duration=round(dur, 2),
            notes="; ".join(notes),
        )
        refs.append(ref)

    save_bank(bank_csv, refs)
    print(f"Saved {len(refs)} reference voices to {bank_csv}")
    return refs
