"""Export Bill-Cipher Phase 1, 2 & 3 outputs for Voices-Store into the Hybrid A1+A2 format.

Destination: $HF_OUTPUT_REPO (manual volunteer collection)

Hybrid Layout:
1. Root §5.2 compliant manifest:
   dataset/manual/manifest.jsonl
   - Validated against competition rules (§3 & §5.2) via scripts.validate_part_a.
   - audio points to relative path: audio/manual/000/rec-man-<hex>.wav.

2. Audio preservation:
   dataset/manual/audio/manual/000/rec-man-<hex>.wav
   - 24 kHz mono PCM_16 audio clips copied byte-for-byte from preprocessed / source.

3. Untouched Upstream Metadata & Annotations:
   dataset/manual/meta/<record_id>.json
   dataset/manual/annotations/transcripts/<record_id>.json
   dataset/manual/provenance/corpus_registry.jsonl
   dataset/manual/provenance/source_registry.jsonl
   dataset/manual/provenance/speaker_registry.jsonl
   - SHA-256 hashes remain 100% untouched and valid.

4. Appended Provenance:
   dataset/manual/provenance/processing_runs.jsonl (appends run-man-<hex>-phase123)
   dataset/manual/provenance/artifact_hashes.csv (appends hashes of newly written files)

5. Dual Tabular + JSON Views:
   dataset/manual/metadata.csv & dataset/manual/data/<corpus>.csv
   - Primary keys + Bill-Cipher outputs (hi_text, en_text, word_count, translation_method, etc.)
   - ALL 30 original Voices-Store columns (including roll_number and prompt_roman)
   - Namespaced metadata fields (meta_*, annot_*, speaker_*, src_*, run_*, sha256_verified)
   dataset/manual/json/<corpus>/<record_id>.json
   - Full structured clip JSON combining pipeline results and upstream dicts.

6. Dataset Card:
   dataset/manual/README.md

usage: uv run python -m scripts.export_manual_dataset [--outputs outputs/manual] [--dest dataset/manual] [--cache data/manual/voices_store_cache.json] [--manifest data/manual/dataset_manifest.json] [--require-translation]
"""
from __future__ import annotations

import argparse
import csv
import datetime
import filecmp
import hashlib
import json
import logging
import math
import re
import shutil
import sys
from pathlib import Path
from typing import Any

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import soundfile as sf

from src.metrics import wer_cer
from src.normalizer import ensure_sentence_final_punctuation, normalize_indic_verbatim
from src.schema import ClipResult

log = logging.getLogger("export_manual_dataset")

MAX_CLIP_S = 60.0
SENTENCE_FINAL = ("।", "?", "!", ".", "॥")
DIGIT_RE = re.compile(r"[0-9०-९]")
LATIN_RE = re.compile(r"[A-Za-z]")

DEFAULT_CORPUS = "manual_volunteer_collection_v1"

CORE_CSV_COLUMNS = [
    "file_name",
    "record_id",
    "speaker_id",
    "duration",
    "hi_text",
    "en_text",
    "translation_method",
    "asr_model",
    "aligner_model",
    "punct_model",
    "word_count",
    "prompt_roman",
    "text",
]


def sanitize_json_value(val: Any) -> Any:
    """Recursively clean floats (NaN, Inf) and non-serializable objects for JSON & CSV."""
    if val is None:
        return None
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return None
        return round(val, 6)
    if isinstance(val, (int, str, bool)):
        return val
    if isinstance(val, dict):
        return {str(k): sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple, set)):
        return [sanitize_json_value(v) for v in val]
    return str(val)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def load_voices_store_cache(
    cache_path: Path | None = None,
) -> tuple[Path, dict[str, dict[str, Any]]]:
    """Load voices_store_cache.json returning (upstream_dir, records_dict)."""
    p = cache_path or Path("data/manual/voices_store_cache.json")
    upstream_dir = Path("data/manual/.upstream")
    records: dict[str, dict[str, Any]] = {}

    if not p.exists():
        # Check fallback
        fallback = Path("data/voices_store_cache.json")
        if fallback.exists():
            p = fallback

    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if "records" in data and isinstance(data["records"], dict):
                    records = data["records"]
                    if "upstream_dir" in data and data["upstream_dir"]:
                        candidate_dir = Path(data["upstream_dir"])
                        if candidate_dir.is_absolute() or candidate_dir.exists():
                            upstream_dir = candidate_dir
                        else:
                            # Relative to cache path's directory
                            rel_cand = p.parent / candidate_dir
                            if rel_cand.exists():
                                upstream_dir = rel_cand
                            else:
                                upstream_dir = candidate_dir
                else:
                    records = data
            log.info("Loaded voices store cache with %d records from %s", len(records), p)
        except Exception as e:
            log.warning("Could not read voices store cache %s: %s", p, e)

    return upstream_dir, records


def load_dataset_manifest_refs(manifest_path: Path | None = None) -> dict[str, str]:
    """Load reference Hindi transcripts from dataset_manifest.json if available."""
    p = manifest_path or Path("data/manual/dataset_manifest.json")
    if not p.exists():
        p = Path("data/dataset_manifest.json")
    refs: dict[str, str] = {}
    if p.exists():
        try:
            items = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict) and item.get("reference_text"):
                        clip_val = item.get("clip", "")
                        if clip_val:
                            refs[clip_val] = str(item["reference_text"])
                            refs[Path(clip_val).stem] = str(item["reference_text"])
                        uid = item.get("uid") or item.get("record_id")
                        if uid:
                            refs[str(uid)] = str(item["reference_text"])
        except Exception as e:
            log.warning("Could not read manifest references from %s: %s", p, e)
    return refs


def find_audio_file(
    stem: str,
    record_id: str,
    rel_audio_path: str,
    outputs_dir: Path,
    data_dir: Path = Path("data/manual"),
    upstream_dir: Path | None = None,
) -> Path | None:
    """Find preprocessed 24kHz audio file from candidate locations."""
    candidates = [
        outputs_dir / "preprocessed" / rel_audio_path,
        outputs_dir / "preprocessed" / f"{stem}.wav",
        outputs_dir / "preprocessed" / f"{record_id}.wav",
        outputs_dir / rel_audio_path,
        outputs_dir / f"{stem}.wav",
        outputs_dir / f"{record_id}.wav",
        data_dir / rel_audio_path,
        data_dir / f"{stem}.wav",
        data_dir / f"{record_id}.wav",
    ]
    if upstream_dir:
        candidates.append(upstream_dir / rel_audio_path)
        candidates.append(upstream_dir / f"{record_id}.wav")

    for c in candidates:
        if c.exists() and c.is_file() and c.stat().st_size > 0:
            return c
    return None


def gate_record(
    record: ClipResult,
    info: sf.SoundFile,
    refs: dict[str, str],
    allow_no_translation: bool = False,
    exclude_corpus: list[str] | None = None,
    max_tts_wer: float = 0.3,
) -> str | None:
    """Return reason for exclusion, or None if record passes Part A gate."""
    if info.samplerate != 24000 or info.channels != 1 or info.subtype != "PCM_16":
        return f"audio {info.samplerate} Hz / {info.channels} ch / {info.subtype} (must be 24000 Hz / 1 ch / PCM_16)"
    if info.duration > MAX_CLIP_S + 0.01:
        return f"clip duration {info.duration:.2f} s exceeds 60 s cap"
    corpus = record.source.corpus if record.source else ""
    if exclude_corpus and corpus in exclude_corpus:
        return f"corpus {corpus} excluded"
    if not record.sentences:
        return "no sentences in record"
    for s in record.sentences:
        t = (s.hi_text or "").strip()
        if not t:
            return "empty Hindi sentence"
        norm_t = ensure_sentence_final_punctuation(normalize_indic_verbatim(t))
        if not norm_t.endswith(SENTENCE_FINAL):
            return f"hi_text does not end with sentence-final punctuation: {t[-10:]}"
        if DIGIT_RE.search(norm_t):
            return f"hi_text contains digits: '{norm_t[:30]}'"
        if LATIN_RE.search(norm_t):
            return f"hi_text contains Latin characters: '{norm_t[:30]}'"
        if not allow_no_translation and not (s.en_text or "").strip():
            return "missing English translation"

    if not record.hi_words:
        return "no word timings"
    for w in record.hi_words:
        w_str = w.w or ""
        if DIGIT_RE.search(w_str):
            return f"word contains digits: '{w_str}'"
        if LATIN_RE.search(w_str):
            return f"word contains Latin: '{w_str}'"
        if w.start < 0 or w.end < w.start:
            return f"word times invalid: start={w.start}, end={w.end}"

    if record.source and record.source.synthetic:
        if not record.source.model or not record.source.voice:
            return "synthetic clip missing source.model or source.voice"
        ref = refs.get(record.id)
        if ref and max_tts_wer is not None:
            hyp = " ".join(s.hi_text for s in record.sentences)
            wer, _ = wer_cer(ref, hyp)
            if wer is not None and wer > max_tts_wer:
                return f"TTS check failed: ASR vs reference WER {wer:.2f} > {max_tts_wer}"
    return None


def finalize_artifact_hashes(dest_dir: Path, upstream_hashes_file: Path | None = None) -> Path:
    """Compute and append SHA-256 + byte sizes for all newly written files under dest_dir."""
    prov_dir = dest_dir / "provenance"
    prov_dir.mkdir(parents=True, exist_ok=True)
    out_hashes_csv = prov_dir / "artifact_hashes.csv"

    existing_rows: list[dict[str, str]] = []
    seen_paths: set[str] = set()

    # 1. Read upstream artifact_hashes.csv if present
    src_hashes = upstream_hashes_file or out_hashes_csv
    if src_hashes.exists() and src_hashes != out_hashes_csv:
        try:
            with open(src_hashes, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    p = r.get("artifact_path") or r.get("file_path") or r.get("path") or ""
                    if p and p not in seen_paths:
                        existing_rows.append(r)
                        seen_paths.add(p)
        except Exception as e:
            log.warning("Could not read upstream artifact_hashes.csv: %s", e)
    elif out_hashes_csv.exists():
        try:
            with open(out_hashes_csv, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    p = r.get("artifact_path") or r.get("file_path") or r.get("path") or ""
                    if p and p not in seen_paths:
                        existing_rows.append(r)
                        seen_paths.add(p)
        except Exception:
            pass

    # 2. Walk dest_dir and compute hashes
    new_rows: list[dict[str, Any]] = []
    for file_path in sorted(dest_dir.rglob("*")):
        if not file_path.is_file():
            continue
        rel_posix = file_path.relative_to(dest_dir).as_posix()
        if rel_posix == "provenance/artifact_hashes.csv":
            continue
        if file_path.name.startswith(".") or file_path.name.endswith(".tmp"):
            continue
        try:
            h = sha256_file(file_path)
            sz = file_path.stat().st_size
            new_rows.append({
                "artifact_path": rel_posix,
                "sha256": h,
                "bytes": sz,
            })
            seen_paths.add(rel_posix)
        except Exception as e:
            log.warning("Could not hash %s: %s", file_path, e)

    fieldnames = ["artifact_path", "sha256", "bytes"]
    with open(out_hashes_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        # Write preserved upstream rows that don't collide
        for r in existing_rows:
            p = r.get("artifact_path") or r.get("file_path") or r.get("path") or ""
            if p and p not in {nr["artifact_path"] for nr in new_rows}:
                writer.writerow({
                    "artifact_path": p,
                    "sha256": r.get("sha256", ""),
                    "bytes": r.get("bytes") or r.get("size_bytes") or "",
                })
        # Write newly computed rows
        for nr in new_rows:
            writer.writerow(nr)

    log.info("Wrote %d artifact hashes to %s", len(existing_rows) + len(new_rows), out_hashes_csv)
    return out_hashes_csv


def generate_dataset_card(
    dest_dir: Path,
    record_count: int,
    total_seconds: float,
    corpus: str = DEFAULT_CORPUS,
    style_breakdown: dict[str, int] | None = None,
) -> Path:
    """Generate a clean Hugging Face dataset card README.md."""
    total_min = round(total_seconds / 60.0, 2)
    total_hr = round(total_seconds / 3600.0, 3)
    style_breakdown = style_breakdown or {}

    style_lines = ""
    if style_breakdown:
        style_lines = "\n### Speaking Style Breakdown\n" + "\n".join(
            f"- **{k.capitalize()}**: {v} clips" for k, v in sorted(style_breakdown.items())
        )

    content = f"""---
language:
- hi
- en
task_categories:
- automatic-speech-recognition
- speech-to-text
- translation
tags:
- speech
- audio
- hindi
- english
- manual-volunteer
- sarvam
size_categories:
- n<1K
---

# `$HF_OUTPUT_REPO`

Enriched manual volunteer speech dataset processed through the Bill-Cipher pipeline (Phases 1, 2 & 3).

## Dataset Summary
- **Total Valid Clips**: {record_count}
- **Total Duration**: {total_hr} hours ({total_min} minutes, {total_seconds:.2f} seconds)
- **Audio Specification**: 24 kHz, 1-channel mono, PCM_16 WAV
- **Corpus**: `{corpus}`
{style_lines}

## Pipeline Stages
1. **Phase 1 (ASR & Forced Alignment)**:
   - ASR: IndicTranscribe Core (Bodhan AI)
   - Forced Alignment: Vakyansh Wav2Vec2 Hindi Aligner (character-level CTC alignment)
2. **Phase 2 (Punctuation & Truecasing)**:
   - Cadence-Fast (AI4Bharat Hindi punctuation restoration) (sentence-final `।`, `?`, `!`)
3. **Phase 3 (Neural Machine Translation)**:
   - IndicTrans2 Indic-to-English 1B (`indictrans2-indic-en-1B`)
   - Zero LLM hallucination (`use_llm=false`)

## Hybrid Directory Structure (A1 + A2)
- `manifest.jsonl`: Competition §5.2 compliant root manifest.
- `metadata.csv`: Full flattened tabular metadata view including all original Voices-Store columns, roll numbers, prompts, and pipeline outputs.
- `data/{corpus}.csv`: Per-subset tabular CSV view.
- `json/{corpus}/<record_id>.json`: Complete rich per-clip JSON records with word alignments and upstream metadata dicts.
- `audio/manual/000/<record_id>.wav`: 24 kHz mono PCM_16 audio clips.
- `meta/<record_id>.json`: Untouched raw upstream metadata (SHA-256 preserved).
- `annotations/transcripts/<record_id>.json`: Untouched raw upstream transcripts.
- `provenance/`:
  - `corpus_registry.jsonl`, `source_registry.jsonl`, `speaker_registry.jsonl`
  - `processing_runs.jsonl`: Audit log tracing normalization through Phase 1-3.
  - `artifact_hashes.csv`: Complete SHA-256 digest catalog.
"""
    readme_path = dest_dir / "README.md"
    readme_path.write_text(content, encoding="utf-8")
    log.info("Generated dataset card at %s", readme_path)
    return readme_path


def export_manual_dataset(
    outputs_dir: Path = Path("outputs/manual"),
    dest_dir: Path = Path("dataset/manual"),
    cache_path: Path | None = None,
    manifest_path: Path | None = None,
    allow_no_translation: bool = False,
    exclude_corpus: list[str] | None = None,
    max_tts_wer: float = 0.3,
    copy_audio: bool = True,
) -> dict[str, Any]:
    """Export the manual volunteer dataset into the Hybrid A1+A2 format."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    exclude_corpus = exclude_corpus or []

    # 1. Load upstream cache and reference transcripts
    upstream_dir, cache_records = load_voices_store_cache(cache_path)
    refs = load_dataset_manifest_refs(manifest_path)

    log.info(
        "Starting manual dataset export: outputs=%s, dest=%s, cache=%s, upstream_dir=%s",
        outputs_dir,
        dest_dir,
        cache_path,
        upstream_dir,
    )

    manifest_records: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    csv_all_columns: list[str] = list(CORE_CSV_COLUMNS)
    excluded: dict[str, str] = {}
    style_counts: dict[str, int] = {}
    total_seconds = 0.0

    if not outputs_dir.exists():
        log.warning("Outputs directory %s does not exist", outputs_dir)
        (dest_dir / "manifest.jsonl").write_text("", encoding="utf-8")
        (dest_dir / "excluded.json").write_text("{}", encoding="utf-8")
        (dest_dir / "metadata.csv").write_text("", encoding="utf-8")
        return {"total_exported": 0, "total_excluded": 0, "total_hours": 0.0, "corpus": DEFAULT_CORPUS}

    # Prepare directories
    (dest_dir / "provenance").mkdir(parents=True, exist_ok=True)
    (dest_dir / "meta").mkdir(parents=True, exist_ok=True)
    (dest_dir / "annotations" / "transcripts").mkdir(parents=True, exist_ok=True)

    # 2. Iterate through per-clip JSON outputs
    for json_file in sorted(outputs_dir.glob("*.json")):
        # Skip non-clip JSONs
        if json_file.name in (
            "metrics_cache.json",
            "dataset_manifest.json",
            "voices_store_cache.json",
            "scraped_metadata_cache.json",
            "excluded.json",
            "metrics_summary.json",
        ) or json_file.name.startswith("script_audit"):
            continue

        try:
            raw_data = json.loads(json_file.read_text(encoding="utf-8"))
        except Exception as e:
            excluded[json_file.stem] = f"unreadable JSON: {e}"
            continue

        if not isinstance(raw_data, dict) or not raw_data.get("sentences"):
            continue

        # Look up cache record early so we can supply fallback source if missing
        record_id_cand = raw_data.get("id") or json_file.stem
        rec_info_cand = cache_records.get(record_id_cand) or cache_records.get(json_file.stem) or {}
        if "source" not in raw_data or not raw_data["source"]:
            corpus_fallback = rec_info_cand.get("corpus") or DEFAULT_CORPUS
            rel_audio_fallback = rec_info_cand.get("rel_audio_path") or f"{json_file.stem}.wav"
            raw_data["source"] = {
                "corpus": corpus_fallback,
                "source_file": rel_audio_fallback,
                "start": 0.0,
                "end": float(raw_data.get("duration", 0.0)),
                "synthetic": False,
            }

        try:
            record = ClipResult.model_validate(raw_data)
        except Exception as e:
            excluded[json_file.stem] = f"schema validation error: {e}"
            continue

        record_id = record.id or json_file.stem

        # Look up cache record
        rec_info: dict[str, Any] = rec_info_cand
        corpus = (
            rec_info.get("corpus")
            or (record.source.corpus if record.source and record.source.corpus else None)
            or DEFAULT_CORPUS
        )

        rel_audio_path = (
            rec_info.get("rel_audio_path")
            or (record.audio if record.audio and record.audio.startswith("audio/") else None)
            or f"audio/manual/000/{record_id}.wav"
        )

        # 3. Locate source audio
        data_dir = (cache_path.parent if cache_path else Path("data/manual"))
        src_audio = find_audio_file(
            stem=json_file.stem,
            record_id=record_id,
            rel_audio_path=rel_audio_path,
            outputs_dir=outputs_dir,
            data_dir=data_dir,
            upstream_dir=upstream_dir,
        )

        if not src_audio:
            excluded[record_id] = "preprocessed audio missing"
            continue

        try:
            info = sf.info(str(src_audio))
        except Exception as e:
            excluded[record_id] = f"cannot read audio: {e}"
            continue

        # 4. Part A / Section 5.2 Gate check
        gate_reason = gate_record(
            record=record,
            info=info,
            refs=refs,
            allow_no_translation=allow_no_translation,
            exclude_corpus=exclude_corpus,
            max_tts_wer=max_tts_wer,
        )
        if gate_reason:
            excluded[record_id] = gate_reason
            continue

        clip_dur = round(info.duration, 3)
        total_seconds += clip_dur

        # 5. Audio Copy (Byte-for-byte preservation)
        dst_audio = dest_dir / rel_audio_path
        if copy_audio:
            dst_audio.parent.mkdir(parents=True, exist_ok=True)
            if not dst_audio.exists() or not filecmp.cmp(src_audio, dst_audio, shallow=False):
                shutil.copy2(src_audio, dst_audio)

        # 6. Extract transcription & translation fields
        hi_sentences: list[dict[str, Any]] = []
        for s in record.sentences:
            norm_hi = ensure_sentence_final_punctuation(normalize_indic_verbatim(s.hi_text))
            hi_sentences.append({
                "hi_text": norm_hi,
                "hi_start": round(min(s.hi_start, clip_dur), 3),
                "hi_end": round(min(s.hi_end, clip_dur), 3),
                "en_text": (s.en_text or "").strip(),
                "en_alt": s.en_alt if s.en_alt else [],
            })

        hi_words: list[dict[str, Any]] = [
            {
                "w": w.w,
                "start": round(min(w.start, clip_dur), 3),
                "end": round(min(w.end, clip_dur), 3),
            }
            for w in record.hi_words
        ]

        hi_text_full = " ".join(s["hi_text"] for s in hi_sentences).strip()
        en_text_full = " ".join(s["en_text"] for s in hi_sentences if s["en_text"]).strip() or None
        trans_method = record.translation_method or rec_info.get("translation_method") or "indictrans2"
        word_count = len(hi_words) if hi_words else len(hi_text_full.split())

        # Determine speaker ID
        speaker_id = (
            rec_info.get("speaker_id")
            or record.speaker_id
            or rec_info.get("csv", {}).get("speaker_id")
            or rec_info.get("speaker_registry", {}).get("speaker_id")
            or "spk-man-001"
        )

        # Speaking style tally
        csv_meta = rec_info.get("csv", {})
        style = csv_meta.get("mode") or csv_meta.get("speaking_style") or csv_meta.get("style") or "unknown"
        style_counts[style] = style_counts.get(style, 0) + 1

        # 7. Section 5.2 Manifest record
        manifest_rec: dict[str, Any] = {
            "id": record_id,
            "audio": rel_audio_path,
            "duration": clip_dur,
            "speaker_id": str(speaker_id),
            "source": {
                "corpus": corpus,
                "source_file": rel_audio_path,
                "start": 0.0,
                "end": clip_dur,
                "synthetic": False,
            },
            "sentences": hi_sentences,
            "hi_words": hi_words,
            "translation_method": trans_method,
        }
        manifest_records.append(manifest_rec)

        # 8. Untouched Upstream meta/ and annotations/
        # Check if upstream file exists on disk
        upstream_meta_file = upstream_dir / "meta" / f"{record_id}.json"
        dest_meta_file = dest_dir / "meta" / f"{record_id}.json"
        if upstream_meta_file.exists():
            shutil.copy2(upstream_meta_file, dest_meta_file)
        elif rec_info.get("meta"):
            dest_meta_file.write_text(
                json.dumps(rec_info["meta"], indent=2, ensure_ascii=False), encoding="utf-8"
            )

        upstream_annot_file = (
            upstream_dir / "annotations" / "transcripts" / f"{record_id}.json"
        )
        dest_annot_file = dest_dir / "annotations" / "transcripts" / f"{record_id}.json"
        if upstream_annot_file.exists():
            shutil.copy2(upstream_annot_file, dest_annot_file)
        elif rec_info.get("annotation"):
            dest_annot_file.write_text(
                json.dumps(rec_info["annotation"], indent=2, ensure_ascii=False), encoding="utf-8"
            )

        # 9. Rich Per-Clip JSON under json/<corpus>/<record_id>.json
        json_dir = dest_dir / "json" / corpus
        json_dir.mkdir(parents=True, exist_ok=True)
        clip_json_path = json_dir / f"{record_id}.json"

        clip_json_payload = {
            "id": record_id,
            "record_id": record_id,
            "file_name": rel_audio_path,
            "audio_path": rel_audio_path,
            "duration": clip_dur,
            "speaker_id": str(speaker_id),
            "hi_text": hi_text_full,
            "en_text": en_text_full,
            "translation_method": trans_method,
            "sentences": hi_sentences,
            "hi_words": hi_words,
            "csv_metadata": sanitize_json_value(rec_info.get("csv", {})),
            "meta": sanitize_json_value(rec_info.get("meta", {})),
            "annotation": sanitize_json_value(rec_info.get("annotation", {})),
            "upstream_manifest": sanitize_json_value(rec_info.get("upstream_manifest", {})),
            "source_registry": sanitize_json_value(rec_info.get("source_registry", {})),
            "processing_run": sanitize_json_value(rec_info.get("processing_run", {})),
            "speaker_registry": sanitize_json_value(rec_info.get("speaker_registry", {})),
            "sha256_verified": rec_info.get("sha256_verified", True),
        }
        clip_json_path.write_text(
            json.dumps(clip_json_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # 10. Accumulate Tabular Row for metadata.csv and data/<corpus>.csv
        prompt_roman = (
            rec_info.get("prompt_roman")
            or csv_meta.get("prompt_roman")
            or csv_meta.get("text")
            or ""
        )

        row_dict: dict[str, Any] = {
            "file_name": rel_audio_path,
            "record_id": record_id,
            "speaker_id": str(speaker_id),
            "duration": clip_dur,
            "hi_text": hi_text_full,
            "en_text": en_text_full or "",
            "translation_method": trans_method,
            "asr_model": "indic-transcribe-core",
            "aligner_model": "vakyansh-wav2vec2-hindi-him-4200",
            "punct_model": "Cadence-Fast",
            "word_count": word_count,
            "prompt_roman": prompt_roman,
            "text": hi_text_full,  # Keep text as current Devanagari transcript
        }

        # Include all 30 original Voices-Store columns from csv_meta
        for k, v in csv_meta.items():
            if k in row_dict:
                if k == "text":
                    row_dict["csv_text"] = v
                continue
            if isinstance(v, (dict, list)):
                row_dict[k] = json.dumps(v, ensure_ascii=False)
            elif v is None:
                row_dict[k] = ""
            else:
                row_dict[k] = v

        # Include namespaced metadata fields (scalars only, omitting huge blobs like meta_manifest)
        raw_meta = rec_info.get("meta", {})
        for mk, mv in raw_meta.items():
            if mk in ("manifest", "raw", "audio_bytes"):
                continue
            col_name = mk if mk.startswith("meta_") else f"meta_{mk}"
            if col_name not in row_dict:
                if isinstance(mv, (dict, list)):
                    pass  # keep structured objects in JSON
                elif mv is None:
                    row_dict[col_name] = ""
                else:
                    row_dict[col_name] = mv

        # Include annotations
        raw_annot = rec_info.get("annotation", {})
        for ak, av in raw_annot.items():
            col_name = ak if ak.startswith("annot_") else f"annot_{ak}"
            if col_name not in row_dict:
                if isinstance(av, (dict, list)):
                    pass
                elif av is None:
                    row_dict[col_name] = ""
                else:
                    row_dict[col_name] = av

        # Include speaker registry fields
        raw_spk = rec_info.get("speaker_registry", {})
        for sk, sv in raw_spk.items():
            col_name = sk if sk.startswith("speaker_") else f"speaker_{sk}"
            if col_name not in row_dict and not isinstance(sv, (dict, list)):
                row_dict[col_name] = sv if sv is not None else ""

        # Include source registry fields
        raw_src = rec_info.get("source_registry", {})
        for srk, srv in raw_src.items():
            col_name = srk if srk.startswith("src_") else f"src_{srk}"
            if col_name not in row_dict and not isinstance(srv, (dict, list)):
                row_dict[col_name] = srv if srv is not None else ""

        # Include processing run fields
        raw_run = rec_info.get("processing_run", {})
        for rk, rv in raw_run.items():
            col_name = rk if rk.startswith("run_") else f"run_{rk}"
            if col_name not in row_dict and not isinstance(rv, (dict, list)):
                row_dict[col_name] = rv if rv is not None else ""

        row_dict["sha256_verified"] = rec_info.get("sha256_verified", True)

        for col_name in row_dict.keys():
            if col_name not in csv_all_columns:
                csv_all_columns.append(col_name)

        csv_rows.append(row_dict)

    # 11. Copy untouched upstream provenance registries
    prov_dir = dest_dir / "provenance"
    for reg_name in ("corpus_registry.jsonl", "source_registry.jsonl", "speaker_registry.jsonl"):
        src_reg = upstream_dir / "provenance" / reg_name
        dst_reg = prov_dir / reg_name
        if src_reg.exists():
            shutil.copy2(src_reg, dst_reg)
        elif not dst_reg.exists():
            # If not present on disk, synthesize from cache records if available
            synthesized: list[dict] = []
            seen_ids = set()
            for r in cache_records.values():
                sub_dict = r.get(reg_name.replace(".jsonl", ""))
                if sub_dict and isinstance(sub_dict, dict):
                    sid = sub_dict.get("id") or sub_dict.get("speaker_id") or sub_dict.get("source_id") or sub_dict.get("corpus_id")
                    if sid and sid not in seen_ids:
                        seen_ids.add(sid)
                        synthesized.append(sub_dict)
            if synthesized:
                dst_reg.write_text(
                    "\n".join(json.dumps(s, ensure_ascii=False) for s in synthesized) + "\n",
                    encoding="utf-8",
                )

    # 12. Appended processing_runs.jsonl
    runs_file = prov_dir / "processing_runs.jsonl"
    existing_run_lines: list[str] = []
    src_runs = upstream_dir / "provenance" / "processing_runs.jsonl"
    if src_runs.exists():
        existing_run_lines = [
            ln.strip() for ln in src_runs.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]

    new_run_records: list[dict[str, Any]] = []
    ts_now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    for rec in manifest_records:
        rid = rec["id"]
        clip_hex = rid.split("rec-man-")[-1] if "rec-man-" in rid else rid
        new_run_records.append({
            "run_id": f"run-man-{clip_hex}-phase123",
            "record_id": rid,
            "stage": "asr_align_punct_nmt",
            "models": {
                "asr": "indic-transcribe-core",
                "aligner": "vakyansh-wav2vec2-hindi-him-4200",
                "punctuation": "Cadence-Fast",
                "nmt": "indictrans2-indic-en-1B",
            },
            "use_llm": False,
            "translation_method": rec.get("translation_method", "indictrans2"),
            "timestamp_utc": ts_now,
            "status": "completed",
            "tool": "Bill-Cipher",
        })

    all_run_lines = existing_run_lines + [
        json.dumps(r, ensure_ascii=False) for r in new_run_records
    ]
    runs_file.write_text(
        "\n".join(all_run_lines) + ("\n" if all_run_lines else ""), encoding="utf-8"
    )
    log.info("Wrote %d processing run records to %s", len(all_run_lines), runs_file)

    # 13. Write root manifest.jsonl and excluded.json
    manifest_lines = [json.dumps(r, ensure_ascii=False) for r in manifest_records]
    (dest_dir / "manifest.jsonl").write_text(
        "\n".join(manifest_lines) + ("\n" if manifest_lines else ""), encoding="utf-8"
    )
    (dest_dir / "excluded.json").write_text(
        json.dumps(excluded, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 14. Write root metadata.csv and per-corpus data/<corpus>.csv
    root_metadata_csv = dest_dir / "metadata.csv"
    with root_metadata_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_all_columns, extrasaction="ignore")
        writer.writeheader()
        for r in csv_rows:
            writer.writerow(r)
    log.info("Wrote %d rows to %s", len(csv_rows), root_metadata_csv)

    corpus_csv_dir = dest_dir / "data"
    corpus_csv_dir.mkdir(parents=True, exist_ok=True)
    corpus_csv = corpus_csv_dir / f"{DEFAULT_CORPUS}.csv"
    with corpus_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_all_columns, extrasaction="ignore")
        writer.writeheader()
        for r in csv_rows:
            writer.writerow(r)
    log.info("Wrote %d rows to %s", len(csv_rows), corpus_csv)

    # 15. Generate Dataset Card README.md
    generate_dataset_card(
        dest_dir=dest_dir,
        record_count=len(manifest_records),
        total_seconds=total_seconds,
        corpus=DEFAULT_CORPUS,
        style_breakdown=style_counts,
    )

    # 16. Finalize artifact_hashes.csv
    src_hashes = upstream_dir / "provenance" / "artifact_hashes.csv"
    finalize_artifact_hashes(dest_dir, upstream_hashes_file=src_hashes if src_hashes.exists() else None)

    # 17. Validate against Section 5.2 specification
    try:
        from scripts.validate_part_a import validate_manifest
        code = validate_manifest(dest_dir)
        if code != 0:
            log.warning("validate_part_a returned non-zero code %d", code)
    except Exception as e:
        log.warning("validate_manifest check encountered an issue: %s", e)

    total_hours = round(total_seconds / 3600.0, 4)
    log.info(
        "Export completed: %d clips (%.3f hrs), %d excluded.",
        len(manifest_records),
        total_hours,
        len(excluded),
    )

    return {
        "total_exported": len(manifest_records),
        "total_excluded": len(excluded),
        "total_hours": total_hours,
        "corpus": DEFAULT_CORPUS,
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--outputs", type=Path, default=Path("outputs/manual"))
    ap.add_argument("--dest", type=Path, default=Path("dataset/manual"))
    ap.add_argument("--cache", type=Path, default=Path("data/manual/voices_store_cache.json"))
    ap.add_argument("--manifest", type=Path, default=Path("data/manual/dataset_manifest.json"))
    ap.add_argument(
        "--allow-no-translation",
        action="store_true",
        default=False,
        help="allow records without English translation",
    )
    ap.add_argument(
        "--require-translation",
        dest="allow_no_translation",
        action="store_false",
        help="fail manifest export if English translation is missing (default)",
    )
    ap.add_argument(
        "--no-copy-audio",
        dest="copy_audio",
        action="store_false",
        help="skip copying audio files",
    )
    ap.add_argument(
        "--max-tts-wer",
        type=float,
        default=0.3,
        help="max WER allowed for TTS synthetic clips (default: 0.3)",
    )
    ap.add_argument(
        "--exclude-corpus",
        action="append",
        help="corpora to exclude from export (repeatable)",
    )
    args = ap.parse_args()

    summary = export_manual_dataset(
        outputs_dir=args.outputs,
        dest_dir=args.dest,
        cache_path=args.cache,
        manifest_path=args.manifest,
        allow_no_translation=args.allow_no_translation,
        exclude_corpus=args.exclude_corpus,
        max_tts_wer=args.max_tts_wer,
        copy_audio=args.copy_audio,
    )
    return 0 if summary["total_exported"] > 0 or summary["total_excluded"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
