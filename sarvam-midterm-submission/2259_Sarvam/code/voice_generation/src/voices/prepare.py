"""Prepare reference clips from own recordings (prep-refs)."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .bank import Reference, append_to_bank
from ..audio.convert import get_duration, prepare_wav, read_audio


def prepare_reference(
    audio_path: str | Path,
    out_dir: str | Path,
    ref_id: str,
    text: str,
    cfg: Any = None,
    asr: Any = None,
    trim: bool = True,
    loudnorm: bool = True,
    pad_end: float = 0.0,
    consent: str = "",
    **meta: Any,
) -> Reference:
    """Convert recording (m4a, mp3, wav) into a clean reference clip and Reference object.
    
    Rules: Clip must be 3-10s (target 4-8s). Consent is required. Clips > 10s cut with warning.
    """
    if not consent or not str(consent).strip():
        raise ValueError(f"Consent is required to use recording {audio_path}. Refusing without consent.")

    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Recording file not found: {audio_path}")

    sample_rate = getattr(cfg, "sample_rate", 24000)
    lo_hard, hi_hard = 3.0, 10.0
    lo_t, hi_t = 4.0, 8.0
    if cfg and hasattr(cfg, "ref_hard_sec"):
        lo_hard, hi_hard = cfg.ref_hard_sec
    if cfg and hasattr(cfg, "ref_target_sec"):
        lo_t, hi_t = cfg.ref_target_sec

    out_wav = Path(out_dir) / f"{ref_id}.wav"
    raw_dur = get_duration(audio_path)
    dur = prepare_wav(
        audio_path,
        out_wav,
        sr=sample_rate,
        trim=trim,
        loudnorm=loudnorm,
        max_sec=hi_hard,
        pad_end=pad_end,
    )

    warnings: list[str] = []
    if dur < lo_hard:
        out_wav.unlink(missing_ok=True)  # don't leave a rejected clip next to the usable ones
        raise ValueError(
            f"reference is only {dur:.1f}s after trimming; OmniVoice needs at least {lo_hard}s. "
            f"Record one complete sentence of {lo_t}-{hi_t}s."
        )
    if raw_dur > hi_hard and dur >= hi_hard - 0.01:
        warnings.append(f"cut to {hi_hard}s; the cut may split a word, so the transcript must match the cut clip")
    if not (lo_t <= dur <= hi_t):
        warnings.append(f"{dur:.1f}s is outside the {lo_t}-{hi_t}s sweet spot (allowed range {lo_hard}-{hi_hard}s)")

    source = "manual"
    if not text or not text.strip():
        if asr is None:
            raise ValueError("no transcript given and no ASR available; pass text or enable auto-transcription")
        y, sr = read_audio(out_wav)
        text = asr.transcribe(y, sr)
        source = "auto"
        warnings.append("transcript was auto-generated; read it and correct it before using this voice")

    # Fields this function sets itself can't also come through **meta (that raised "got multiple
    # values"); unknown metadata (e.g. age) goes into Reference.extra instead of raising.
    meta = dict(meta)
    speaker = meta.pop("speaker", None) or ref_id.split("_")[0]
    user_notes = meta.pop("notes", "")
    for k in ("id", "file", "text", "text_source", "consent", "duration"):
        meta.pop(k, None)
    extra = dict(meta.pop("extra", None) or {})
    extra.update({k: meta.pop(k) for k in list(meta) if k not in Reference.__dataclass_fields__})
    return Reference(
        id=ref_id,
        speaker=speaker,
        file=str(out_wav),
        text=text.strip(),
        text_source=source,
        consent=consent,
        duration=round(dur, 2),
        notes="; ".join(n for n in (*warnings, user_notes) if n),
        extra=extra,
        **meta,
    )


def prep_refs(table_path: str | Path, audio_dir: str | Path, out_dir: str | Path, bank_csv: str | Path) -> list[Reference]:
    """Batch prepare references from a table and append to bank CSV."""
    table_path = Path(table_path)
    audio_dir = Path(audio_dir)
    out_dir = Path(out_dir)
    bank_csv = Path(bank_csv)

    if not table_path.exists():
        raise FileNotFoundError(f"References table not found: {table_path}")

    prepared = []
    errors: list[str] = []
    # utf-8-sig: tables saved by Excel start with a BOM, which used to hide the 'id' column
    with open(table_path, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, 1):
            rel_file = (row.get("file") or "").strip()
            src_audio = audio_dir / rel_file if not Path(rel_file).is_absolute() else Path(rel_file)
            # Default id: the recording's file name (distinct per person), not ref_0001 / ref_0002,
            # which all became speaker "ref"
            ref_id = (row.get("id") or "").strip() or (Path(rel_file).stem if rel_file else f"ref_{idx:04d}")
            try:
                ref = prepare_reference(
                    audio_path=src_audio,
                    out_dir=out_dir,
                    ref_id=ref_id,
                    text=row.get("text", "") or "",
                    consent=row.get("consent", "") or "",
                    speaker=(row.get("speaker") or "").strip() or None,
                    gender=row.get("gender", "") or "",
                    native_language=row.get("native_language", "") or "",
                    state=row.get("state", "") or "",
                    district=row.get("district", "") or "",
                )
            except (ValueError, FileNotFoundError) as e:
                # One bad row no longer aborts the whole batch half-way
                errors.append(f"row {idx} ({rel_file or ref_id}): {e}")
                continue
            append_to_bank(bank_csv, ref)
            prepared.append(ref)
    if errors:
        print(f"prep-refs: {len(prepared)} prepared, {len(errors)} skipped:")
        for e in errors:
            print(f"  - {e}")
    return prepared
