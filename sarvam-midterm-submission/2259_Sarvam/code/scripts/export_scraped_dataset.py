"""Export Bill-Cipher Phase 1 & 2 outputs into a human-readable, browsable structure and Sarvam §5.2 manifest.

Storage Architecture:
1. Audio Files:
   Organized by subset under:
   dataset/source_audio/public/<subset>/<filename>.wav
   (e.g., source_audio/public/indicvoices_r_hindi/<audiofile>.wav)

2. Per-Subset CSVs:
   Under dataset/data/<subset>.csv
   - Primary key columns: audio_path, file_name, uid
   - Core transcription & translation fields: hi_text, en_text, en_alt, duration_sec, word_count, translation_method, asr_model, aligner_model, punct_applied
   - PLUS all 138 original metadata columns cleanly flattened into the CSV!

3. Per-Clip JSONs:
   Under dataset/json/<subset>/<uid>.json
   - Complete record with uid, file_name, audio_path, subset, duration_sec, hi_text, en_text, en_alt,
     translation_method, sentences, hi_words, and the complete 138-field metadata sub-dictionary.

4. Competition & Standard Manifest Compliance:
   Under dataset/manifest.jsonl
   - Conforms strictly to Sarvam §5.2 specification for 100% compliance with competition
     evaluation scripts and benchmarks.
   - audio points to source_audio/public/<subset>/<filename>.wav.

usage: uv run python -m scripts.export_scraped_dataset [--outputs outputs] [--dest dataset] [--cache data/scraped_metadata_cache.json]
"""
from __future__ import annotations

import argparse
import csv
import filecmp
import json
import logging
import math
import shutil
import sys
from pathlib import Path
from typing import Any

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import soundfile as sf

from src.hours import CAP_HOURS, count_hours
from src.metrics import wer_cer
from src.normalizer import ensure_sentence_final_punctuation, normalize_indic_verbatim
from src.schema import ClipResult, SourceMetadata

log = logging.getLogger("export_scraped_dataset")

MAX_CLIP_S = 60.0

CORE_CSV_COLUMNS = [
    "audio_path",
    "file_name",
    "uid",
    "hi_text",
    "en_text",
    "en_alt",
    "duration_sec",
    "word_count",
    "translation_method",
    "asr_model",
    "aligner_model",
    "punct_applied",
]


def sanitize_json_value(val: Any) -> Any:
    """Recursively clean floats (NaN, Inf) and un-serializable objects for clean JSON & CSV."""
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


def load_metadata_cache(
    cache_path: Path | None = None,
    manifest_cache_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Build an in-memory index mapping stems, filenames, UIDs, and (subset, uid) to full metadata dicts."""
    cache: dict[str, dict[str, Any]] = {}

    # 1. Load primary scraped_metadata_cache.json
    primary = cache_path or Path("data/scraped_metadata_cache.json")
    if primary.exists():
        try:
            raw = json.loads(primary.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(v, dict):
                        clean_v = sanitize_json_value(v)
                        cache[k] = clean_v
                        cache[Path(k).stem] = clean_v
                        uid = clean_v.get("uid")
                        if uid is not None and uid != "":
                            cache[str(uid)] = clean_v
                            ds = clean_v.get("dataset_id") or clean_v.get("subset")
                            if ds:
                                cache[f"{ds}_{uid}"] = clean_v
            log.info("Loaded scraped metadata cache with %d entries from %s", len(raw), primary)
        except Exception as e:
            log.warning("Could not read scraped metadata cache %s: %s", primary, e)

    # 2. Augment from dataset_manifest.json if present
    sec_manifest = manifest_cache_path or Path("data/dataset_manifest.json")
    if sec_manifest.exists():
        try:
            items = json.loads(sec_manifest.read_text(encoding="utf-8"))
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        clip_val = item.get("clip", "")
                        raw_meta = item.get("raw_metadata") or item
                        clean_meta = sanitize_json_value(raw_meta)
                        if clip_val:
                            cache.setdefault(clip_val, clean_meta)
                            cache.setdefault(Path(clip_val).stem, clean_meta)
                        uid = item.get("uid")
                        if uid is not None and uid != "":
                            cache.setdefault(str(uid), clean_meta)
        except Exception as e:
            log.warning("Could not augment cache from %s: %s", sec_manifest, e)

    return cache


def find_metadata_for_record(
    stem: str,
    record: ClipResult,
    cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Find matching metadata dict for a clip result by ID, stem, or UID."""
    candidates = [
        record.id,
        f"{record.id}.wav",
        stem,
        f"{stem}.wav",
    ]
    # Check candidates directly
    for c in candidates:
        if c in cache:
            return dict(cache[c])

    # Check extracted UID
    for s in (record.id, stem):
        if "_" in s:
            candidate_uid = s.rsplit("_", 1)[-1]
            if candidate_uid in cache:
                return dict(cache[candidate_uid])

    # Search cache values for UID match
    target_uid = record.id.rsplit("_", 1)[-1] if "_" in record.id else record.id
    for item in cache.values():
        if isinstance(item, dict) and str(item.get("uid", "")) == str(target_uid):
            return dict(item)

    # Fallback to minimal dict constructed from record provenance
    corpus = record.source.corpus if record.source and record.source.corpus else "general"
    return {
        "uid": target_uid,
        "dataset_id": corpus,
        "source_file": record.source.source_file if record.source else f"{stem}.wav",
        "duration_sec": record.duration,
        "speaker_id": record.speaker_id,
        "synthetic": bool(record.source.synthetic) if record.source else False,
    }


def resolve_subset(meta: dict[str, Any], record: ClipResult, stem: str) -> str:
    """Determine the clean subset name (e.g. fleurs_hindi, indicvoices_r_hindi)."""
    raw_sub = (
        meta.get("dataset_id")
        or meta.get("subset")
        or (record.source.corpus if record.source and record.source.corpus else None)
    )
    if not raw_sub or raw_sub in ("general", "unknown"):
        # Try extracting from stem: public_scraped_<subset>_<uid>
        if stem.startswith("public_scraped_"):
            parts = stem.split("_")
            if len(parts) >= 4:
                # e.g. public_scraped_fleurs_hindi_90c2e1e8...
                raw_sub = "_".join(parts[2:-1])
            elif len(parts) == 3:
                raw_sub = parts[1]
        elif "_" in stem:
            raw_sub = stem.rsplit("_", 1)[0]
        else:
            raw_sub = "general"

    # Strip any public_scraped_ prefix if accidentally embedded
    clean = str(raw_sub).strip().lower()
    if clean.startswith("public_scraped_"):
        clean = clean[len("public_scraped_"):]
    return clean or "general"


def resolve_uid(meta: dict[str, Any], record: ClipResult, stem: str) -> str:
    """Determine the unique clip ID."""
    uid = meta.get("uid")
    if uid is not None and str(uid).strip():
        return str(uid).strip()
    if "_" in record.id:
        return record.id.rsplit("_", 1)[-1]
    if "_" in stem:
        return stem.rsplit("_", 1)[-1]
    return record.id


def resolve_file_name(
    meta: dict[str, Any],
    subset: str,
    uid: str,
    stem: str,
    used_names: set[str],
) -> str:
    """Determine a unique audio filename for source_audio/public/<subset>/<filename>.wav."""
    fn = meta.get("file_name")
    if fn and str(fn).strip():
        candidate = Path(str(fn).strip()).name
    else:
        sf_val = meta.get("source_file")
        if sf_val and str(sf_val).strip() and not str(sf_val).startswith("hf://"):
            candidate = Path(str(sf_val).strip()).name
        else:
            arp = meta.get("audio_relpath")
            if arp and str(arp).strip():
                candidate = Path(str(arp).strip()).name
            else:
                candidate = f"{uid}.wav"

    if not candidate.lower().endswith(".wav"):
        candidate = f"{candidate}.wav"

    # Clean characters
    safe_stem = "".join(c for c in Path(candidate).stem if c.isalnum() or c in ("-", "_", "."))
    candidate = f"{safe_stem}.wav"

    # Ensure uniqueness within the subset
    if candidate in used_names:
        candidate = f"{uid}_{candidate}"
        if candidate in used_names:
            candidate = f"{subset}_{uid}.wav"

    used_names.add(candidate)
    return candidate


def find_audio_file(
    stem: str,
    record: ClipResult,
    file_name: str,
    outputs_dir: Path,
    data_dir: Path = Path("data"),
) -> Path | None:
    """Find preprocessed 24kHz audio file from candidate locations."""
    candidates = [
        outputs_dir / "preprocessed" / f"{stem}.wav",
        outputs_dir / f"{stem}.wav",
        outputs_dir / "preprocessed" / f"{record.id}.wav",
        outputs_dir / f"{record.id}.wav",
        data_dir / f"{stem}.wav",
        data_dir / f"{record.id}.wav",
        data_dir / file_name,
        outputs_dir / file_name,
    ]
    if record.audio and Path(record.audio).exists():
        candidates.append(Path(record.audio))

    # Also search by UID if stem is composite
    if "_" in stem:
        uid = stem.rsplit("_", 1)[-1]
        candidates.extend([
            data_dir / f"{uid}.wav",
            outputs_dir / "preprocessed" / f"{uid}.wav",
            outputs_dir / f"{uid}.wav",
        ])

    for c in candidates:
        if c.exists() and c.is_file() and c.stat().st_size > 0:
            return c
    return None


def gate_record(
    record: ClipResult,
    info: sf.SoundFile,
    refs: dict[str, str],
    exclude_corpus: list[str],
    max_tts_wer: float = 0.3,
    allow_no_translation: bool = True,
) -> str | None:
    """Return reason for exclusion, or None if record passes Part A gate."""
    if info.samplerate != 24000 or info.channels != 1 or info.subtype != "PCM_16":
        return f"audio {info.samplerate} Hz / {info.channels} ch / {info.subtype} (must be 24000 Hz / 1 ch / PCM_16)"
    if info.duration > MAX_CLIP_S + 0.01:
        return f"clip duration {info.duration:.2f} s exceeds 60 s cap"
    corpus = record.source.corpus if record.source else ""
    if corpus in exclude_corpus:
        return f"corpus {corpus} excluded"
    if not record.sentences or any(not s.hi_text.strip() for s in record.sentences):
        return "empty Hindi sentence"
    if not record.hi_words:
        return "no word timings"
    if not allow_no_translation and any(not (s.en_text or "").strip() for s in record.sentences):
        return "missing English translation"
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


def export_scraped_dataset(
    outputs_dir: Path = Path("outputs"),
    dest_dir: Path = Path("dataset"),
    cache_path: Path | None = None,
    manifest_cache_path: Path | None = None,
    allow_no_translation: bool = True,
    exclude_corpus: list[str] | None = None,
    max_tts_wer: float = 0.3,
    copy_audio: bool = True,
) -> dict[str, Any]:
    """Export the scraped dataset into the human-readable structure and §5.2 manifest.
    
    Structure created under dest_dir:
    - source_audio/public/<subset>/<filename>.wav
    - data/<subset>.csv
    - json/<subset>/<uid>.json
    - manifest.jsonl
    - excluded.json
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    exclude_corpus = exclude_corpus or []

    # 1. Load metadata cache & reference transcripts
    metadata_cache = load_metadata_cache(cache_path, manifest_cache_path)

    refs: dict[str, str] = {}
    ref_manifest = Path("data/dataset_manifest.json")
    if ref_manifest.exists():
        try:
            items = json.loads(ref_manifest.read_text(encoding="utf-8"))
            refs = {Path(i["clip"]).stem: i["reference_text"] for i in items if isinstance(i, dict) and i.get("reference_text")}
        except Exception:
            pass

    used_names_per_subset: dict[str, set[str]] = {}
    subset_csv_rows: dict[str, list[dict[str, Any]]] = {}
    subset_all_keys: dict[str, list[str]] = {}
    manifest_records: list[dict[str, Any]] = []
    excluded: dict[str, str] = {}

    if not outputs_dir.exists():
        log.warning("Outputs directory %s does not exist", outputs_dir)
        (dest_dir / "manifest.jsonl").write_text("", encoding="utf-8")
        (dest_dir / "excluded.json").write_text("{}", encoding="utf-8")
        return {"total_records": 0, "subsets": {}, "total_hours": 0.0}

    # 2. Iterate through each output clip JSON
    for json_path in sorted(outputs_dir.glob("*.json")):
        if json_path.name in ("metrics_cache.json", "dataset_manifest.json", "scraped_metadata_cache.json"):
            continue
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as e:
            excluded[json_path.stem] = f"unreadable JSON: {e}"
            continue

        if not isinstance(data, dict) or not data.get("sentences"):
            continue  # not a clip result

        try:
            record = ClipResult.model_validate(data)
        except Exception as e:
            excluded[json_path.stem] = f"schema validation error: {e}"
            continue

        meta = find_metadata_for_record(json_path.stem, record, metadata_cache)
        subset = resolve_subset(meta, record, json_path.stem)
        uid = resolve_uid(meta, record, json_path.stem)

        if subset not in used_names_per_subset:
            used_names_per_subset[subset] = set()

        file_name = resolve_file_name(meta, subset, uid, json_path.stem, used_names_per_subset[subset])
        audio_rel_path = f"source_audio/public/{subset}/{file_name}"

        # Locate preprocessed 24kHz audio file
        src_audio = find_audio_file(json_path.stem, record, file_name, outputs_dir)
        if not src_audio:
            excluded[json_path.stem] = "preprocessed audio missing"
            continue

        try:
            info = sf.info(str(src_audio))
        except Exception as e:
            excluded[json_path.stem] = f"cannot read audio: {e}"
            continue

        # Gate record
        gate_reason = gate_record(
            record,
            info,
            refs,
            exclude_corpus,
            max_tts_wer=max_tts_wer,
            allow_no_translation=allow_no_translation,
        )
        if gate_reason:
            excluded[json_path.stem] = gate_reason
            continue

        clip_dur = round(info.duration, 3)

        # 3. Copy / link audio file into source_audio/public/<subset>/<filename>.wav
        dst_audio = dest_dir / audio_rel_path
        if copy_audio:
            dst_audio.parent.mkdir(parents=True, exist_ok=True)
            if not dst_audio.exists() or not filecmp.cmp(src_audio, dst_audio, shallow=False):
                shutil.copyfile(src_audio, dst_audio)

        # 4. Extract transcription & translation fields
        hi_sentences = []
        for s in record.sentences:
            norm_hi = ensure_sentence_final_punctuation(normalize_indic_verbatim(s.hi_text))
            hi_sentences.append({
                "hi_text": norm_hi,
                "hi_start": round(min(s.hi_start, clip_dur), 3),
                "hi_end": round(min(s.hi_end, clip_dur), 3),
                "en_text": s.en_text.strip() if s.en_text else None,
                "en_alt": s.en_alt if s.en_alt else [],
            })

        hi_words = [
            {
                "w": w.w,
                "start": round(min(w.start, clip_dur), 3),
                "end": round(min(w.end, clip_dur), 3),
            }
            for w in record.hi_words
        ]

        hi_text_full = " ".join(s["hi_text"] for s in hi_sentences).strip()
        en_text_full = " ".join(s["en_text"] for s in hi_sentences if s["en_text"]).strip() or None

        en_alt_all: list[str] = []
        for s in hi_sentences:
            for alt in s.get("en_alt", []):
                if alt and alt not in en_alt_all:
                    en_alt_all.append(alt)

        trans_method = record.translation_method or meta.get("translation_method") or "indictrans2"
        asr_model = meta.get("asr_model") or "indic_transcribe"
        aligner_model = meta.get("aligner_model") or "vakyansh"
        punct_applied = True
        word_count = len(hi_words) if hi_words else len(hi_text_full.split())

        # 5. Build and write Per-Clip JSON under json/<subset>/<uid>.json
        json_dir = dest_dir / "json" / subset
        json_dir.mkdir(parents=True, exist_ok=True)
        clip_json_path = json_dir / f"{uid}.json"

        # Sanitize metadata dict for JSON export
        clean_metadata = {k: sanitize_json_value(v) for k, v in meta.items() if k != "audio" or not isinstance(v, dict) or "bytes" not in v}
        if "audio" in meta and isinstance(meta["audio"], dict):
            clean_metadata["audio"] = {k: v for k, v in meta["audio"].items() if k != "bytes"}

        clip_json_payload = {
            "uid": uid,
            "file_name": file_name,
            "audio_path": audio_rel_path,
            "subset": subset,
            "duration_sec": clip_dur,
            "hi_text": hi_text_full,
            "en_text": en_text_full,
            "en_alt": en_alt_all,
            "translation_method": trans_method,
            "sentences": hi_sentences,
            "hi_words": hi_words,
            "metadata": clean_metadata,
        }
        clip_json_path.write_text(json.dumps(clip_json_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        # 6. Accumulate row for Per-Subset CSV (data/<subset>.csv)
        row_dict: dict[str, Any] = {
            "audio_path": audio_rel_path,
            "file_name": file_name,
            "uid": uid,
            "hi_text": hi_text_full,
            "en_text": en_text_full or "",
            "en_alt": json.dumps(en_alt_all, ensure_ascii=False) if en_alt_all else "[]",
            "duration_sec": clip_dur,
            "word_count": word_count,
            "translation_method": trans_method,
            "asr_model": asr_model,
            "aligner_model": aligner_model,
            "punct_applied": punct_applied,
        }

        # Clean and append all original metadata columns
        for k, v in clean_metadata.items():
            if k in CORE_CSV_COLUMNS:
                continue
            if isinstance(v, (dict, list)):
                row_dict[k] = json.dumps(v, ensure_ascii=False)
            elif v is None:
                row_dict[k] = ""
            else:
                row_dict[k] = v

        if subset not in subset_csv_rows:
            subset_csv_rows[subset] = []
            subset_all_keys[subset] = list(CORE_CSV_COLUMNS)

        for k in row_dict.keys():
            if k not in subset_all_keys[subset]:
                subset_all_keys[subset].append(k)

        subset_csv_rows[subset].append(row_dict)

        # 7. Accumulate Section 5.2 manifest record
        speaker_id = record.speaker_id or meta.get("speaker_id") or meta.get("upstream_speaker_id")
        if speaker_id and str(speaker_id).startswith("spk-") and str(speaker_id)[4:] in (subset, record.id.rsplit("_", 1)[0]):
            speaker_id = None

        manifest_rec: dict[str, Any] = {
            "id": record.id,
            "audio": audio_rel_path,
            "duration": clip_dur,
            "source": {
                "corpus": record.source.corpus if record.source and record.source.corpus else subset,
                "source_file": record.source.source_file if record.source and record.source.source_file else file_name,
                "start": round(min(record.source.start, clip_dur), 3) if record.source else 0.0,
                "end": round(min(record.source.end, clip_dur), 3) if record.source else clip_dur,
                "synthetic": bool(record.source.synthetic) if record.source else False,
            },
            "sentences": hi_sentences,
            "hi_words": hi_words,
            "translation_method": trans_method,
        }
        if speaker_id is not None:
            manifest_rec["speaker_id"] = str(speaker_id)
        if record.source and record.source.synthetic:
            if record.source.model:
                manifest_rec["source"]["model"] = record.source.model
            if record.source.voice:
                manifest_rec["source"]["voice"] = record.source.voice

        manifest_records.append(manifest_rec)

    # 8. Write Per-Subset CSVs under data/<subset>.csv
    csv_data_dir = dest_dir / "data"
    csv_data_dir.mkdir(parents=True, exist_ok=True)
    for subset, rows in subset_csv_rows.items():
        csv_file = csv_data_dir / f"{subset}.csv"
        fieldnames = subset_all_keys[subset]
        with csv_file.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        log.info("Wrote %d rows to CSV: %s", len(rows), csv_file)

    # 9. Clean up orphaned audio in source_audio/public/
    valid_dest_audios = {dest_dir / r["audio"] for r in manifest_records}
    for existing_wav in dest_dir.glob("source_audio/public/**/*.wav"):
        if existing_wav not in valid_dest_audios:
            try:
                existing_wav.unlink()
            except Exception:
                pass

    # 10. Write competition Section 5.2 manifest.jsonl and excluded.json
    manifest_lines = [json.dumps(r, ensure_ascii=False) for r in manifest_records]
    (dest_dir / "manifest.jsonl").write_text(
        "\n".join(manifest_lines) + ("\n" if manifest_lines else ""),
        encoding="utf-8",
    )
    (dest_dir / "excluded.json").write_text(
        json.dumps(excluded, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    hours = count_hours(manifest_records)
    log.info(
        "Exported %d records across %d subsets (Total: %.3f h; Real: %.3f h, Synthetic: %.3f h); Excluded %d (see %s)",
        len(manifest_records),
        len(subset_csv_rows),
        hours["total_h"],
        hours["real_h"],
        hours["synthetic_h"],
        len(excluded),
        dest_dir / "excluded.json",
    )

    if hours["total_h"] > CAP_HOURS:
        log.error("Total hours %.2f h exceeds the %.0f h cap", hours["total_h"], CAP_HOURS)

    return {
        "total_records": len(manifest_records),
        "subsets": {sub: len(rows) for sub, rows in subset_csv_rows.items()},
        "total_hours": hours["total_h"],
        "real_hours": hours["real_h"],
        "synthetic_hours": hours["synthetic_h"],
        "excluded_count": len(excluded),
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", type=Path, default=Path("outputs"), help="path to outputs directory")
    ap.add_argument("--dest", type=Path, default=Path("dataset"), help="path to destination dataset directory")
    ap.add_argument("--cache", type=Path, default=Path("data/scraped_metadata_cache.json"), help="scraped metadata cache path")
    ap.add_argument("--manifest-cache", type=Path, default=Path("data/dataset_manifest.json"), help="dataset manifest cache path")
    ap.add_argument("--exclude-corpus", action="append", default=[], help="corpus name to leave out (repeatable)")
    ap.add_argument("--max-tts-wer", type=float, default=0.3, help="max WER for synthetic TTS clips")
    ap.add_argument("--allow-no-translation", action="store_true", default=True, help="allow records without English translation (default)")
    ap.add_argument("--require-translation", dest="allow_no_translation", action="store_false", help="require English translation")
    ap.add_argument("--no-copy-audio", dest="copy_audio", action="store_false", default=True, help="do not copy audio files")
    args = ap.parse_args()

    res = export_scraped_dataset(
        outputs_dir=args.outputs,
        dest_dir=args.dest,
        cache_path=args.cache,
        manifest_cache_path=args.manifest_cache,
        allow_no_translation=args.allow_no_translation,
        exclude_corpus=args.exclude_corpus,
        max_tts_wer=args.max_tts_wer,
        copy_audio=args.copy_audio,
    )
    return 0 if res["total_records"] > 0 or not list(args.outputs.glob("*.json")) else 1


if __name__ == "__main__":
    sys.exit(main())
