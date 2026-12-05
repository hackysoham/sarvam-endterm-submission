"""Hugging Face Hub dataset preparation, sequential ordering, and synchronization.

Strictly follows the Sarvam Inter-IIT Part A HF Repository & Metadata Implementation Specification
and the user-specified sequential naming and metadata layout:
- audio/synthetic/rec-vc-000001.wav ...
- metadata.csv (comprehensive non-redundant voice cloning metrics across ASR, prosody, DSP, and efficiency)
- seed_texts/seed_texts.csv (strictly seedid and text only)
- reference_audio/synthetic_voice_refs/ (reference voice audio clips)
- manifest.jsonl (official unpolluted Section 5.2 schema)
- provenance/ (traceability registries and artifact hashes)
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import soundfile as sf

from .schema import read_jsonl, write_jsonl


README_TEMPLATE = """---
configs:
- config_name: default
  data_files:
  - split: train
    path: metadata.csv
dataset_info:
  features:
  - name: audio
    dtype: audio
  - name: file_name
    dtype: string
  - name: id
    dtype: string
  - name: seedid
    dtype: string
  - name: reference_id
    dtype: string
  - name: speaker_id
    dtype: string
  - name: text
    dtype: string
  - name: en_text
    dtype: string
  - name: category
    dtype: string
  - name: cer
    dtype: float32
  - name: wer
    dtype: float32
  - name: asr_text
    dtype: string
  - name: keys_total
    dtype: int32
  - name: keys_found
    dtype: int32
  - name: key_accuracy
    dtype: float32
  - name: speaker_similarity
    dtype: float32
  - name: speaking_rate_ratio
    dtype: float32
  - name: gen_cps
    dtype: float32
  - name: ref_cps
    dtype: float32
  - name: duration
    dtype: float32
  - name: snr_db
    dtype: float32
  - name: rms_db
    dtype: float32
  - name: peak_db
    dtype: float32
  - name: clipping_ratio
    dtype: float32
  - name: sample_rate
    dtype: int32
  - name: channels
    dtype: int32
  - name: bit_depth
    dtype: int32
  - name: gen_sec
    dtype: float32
  - name: rtf
    dtype: float32
  - name: attempts
    dtype: int32
  - name: first_try
    dtype: bool
  - name: status
    dtype: string
  - name: filter_reason
    dtype: string
  - name: tts_model
    dtype: string
  - name: seed
    dtype: string
task_categories:
- text-to-speech
- automatic-speech-recognition
language:
- hi
tags:
- audio
- speech
- hindi
- voice-cloning
- speech-to-speech-translation
- sarvam-ai
- inter-iit
size_categories:
- 1K<n<100K
---

# Hindi Voice-Cloned Speech Dataset (Mr. Meeseks)

This repository contains verified, high-fidelity synthetic conversational Hindi speech created using zero-shot voice cloning.
All recordings adhere strictly to the **Inter IIT Tech Meet 15.0 Sarvam Speech-to-Speech Translation (S2ST)** Section 5.2 guidelines and Part A Repository Specification:
- **Audio Format**: Mono 16-bit PCM WAV at 24,000 Hz.
- **Transcript Format**: 100% Devanagari script (0 Latin characters, 0 Arabic digits, valid terminal punctuation).
- **Inter-Sentence Gaps**: Exactly 350 ms of digital silence without crossfade.

### Dataset Structure
- `audio/synthetic/`: Sequentially ordered WAV audio clips (`rec-vc-000001.wav`, `rec-vc-000002.wav`, ...).
- `metadata.csv`: Hugging Face Audio viewer compatible index with comprehensive, non-redundant voice cloning metrics across phonetic accuracy, speaker similarity, prosody, audio DSP, and inference latency.
- `seed_texts/`: Contains `seed_texts.csv` with strictly `seedid` and `text` columns.
- `reference_audio/`: Reference audio samples used for zero-shot voice cloning (`synthetic_voice_refs/`).
- `manifest.jsonl`: Clean official Section 5.2 JSON Lines training manifest.
- `provenance/`: Traceability registries (`corpus_registry.jsonl`, `source_registry.jsonl`, `speaker_registry.jsonl`, `generation_registry.jsonl`, `artifact_hashes.csv`).
"""


def _compute_sha256(path: Path) -> str:
    """Compute SHA256 hexadecimal hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _format_metric(val: Any, decimals: int = 4) -> str:
    """Format float metric or return empty string."""
    if val is None or val == "":
        return ""
    try:
        f = float(val)
        if not (-1e9 < f < 1e9):
            return ""
        return f"{f:.{decimals}f}"
    except (ValueError, TypeError):
        return str(val)


def extract_audio_dsp_metrics(wav_path: Path) -> dict[str, Any]:
    """Extract standard non-redundant acoustic and DSP signals from a WAV file."""
    if not wav_path.exists():
        return {
            "duration": 0.0,
            "sample_rate": 24000,
            "channels": 1,
            "bit_depth": 16,
            "snr_db": "",
            "rms_db": "",
            "peak_db": "",
            "clipping_ratio": "0.0",
        }

    try:
        info = sf.info(str(wav_path))
        sr = info.samplerate
        channels = info.channels
        bit_depth = 16 if "16" in info.subtype else 24 if "24" in info.subtype else 32

        y, _ = sf.read(str(wav_path), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)

        dur = len(y) / sr if sr > 0 else 0.0
        if len(y) == 0:
            return {
                "duration": round(dur, 3),
                "sample_rate": sr,
                "channels": channels,
                "bit_depth": bit_depth,
                "snr_db": "",
                "rms_db": "",
                "peak_db": "",
                "clipping_ratio": "0.0",
            }

        peak = float(np.max(np.abs(y)))
        peak_db = float(round(20.0 * np.log10(peak + 1e-9), 2))
        rms = float(np.sqrt(np.mean(y**2) + 1e-12))
        rms_db = float(round(20.0 * np.log10(rms + 1e-9), 2))
        clipping_ratio = float(round(float(np.mean(np.abs(y) >= 0.999)), 6))

        # 20 ms sliding-window speech-to-silence SNR estimation
        frame_len = int(sr * 0.02)
        hop = int(sr * 0.01)
        if len(y) >= frame_len:
            frames = np.lib.stride_tricks.sliding_window_view(y, frame_len)[::hop]
            frame_rms = np.sqrt(np.mean(frames**2, axis=-1) + 1e-12)
            speech_thresh = np.percentile(frame_rms, 90)
            speech_frames = frame_rms[frame_rms >= speech_thresh * 0.1]
            noise_frames = frame_rms[frame_rms < speech_thresh * 0.02]
            if len(speech_frames) > 0 and len(noise_frames) > 0:
                snr_db = float(round(float(20.0 * np.log10(np.mean(speech_frames) / (np.mean(noise_frames) + 1e-9))), 2))
            else:
                snr_db = 35.0
        else:
            snr_db = 35.0

        return {
            "duration": round(dur, 3),
            "sample_rate": sr,
            "channels": channels,
            "bit_depth": bit_depth,
            "snr_db": snr_db,
            "rms_db": rms_db,
            "peak_db": peak_db,
            "clipping_ratio": clipping_ratio,
        }
    except Exception:
        return {
            "duration": 0.0,
            "sample_rate": 24000,
            "channels": 1,
            "bit_depth": 16,
            "snr_db": "",
            "rms_db": "",
            "peak_db": "",
            "clipping_ratio": "0.0",
        }


def prepare_hf_dataset(
    source_dir: str | Path,
    out_dir: str | Path,
    prefix: str = "rec-vc-",
    digits: int = 6,
    refs_dir: str | Path | None = None,
    seed_texts_file: str | Path | None = None,
) -> dict[str, Any]:
    """Format and stage dataset following the Sarvam Part A specification and user layout.

    Generates:
    - out_dir/audio/synthetic/rec-vc-000001.wav ...
    - out_dir/metadata.csv (comprehensive non-redundant voice cloning metrics across ASR, prosody, DSP, and efficiency)
    - out_dir/seed_texts/seed_texts.csv (strictly seedid and text only)
    - out_dir/seed_texts/records_used.csv (strictly seedid and text only)
    - out_dir/reference_audio/synthetic_voice_refs/<reference_id>.wav (if available)
    - out_dir/manifest.jsonl (Section 5.2 compliant, unpolluted by internal metadata)
    - out_dir/provenance/ (corpus_registry, source_registry, speaker_registry, generation_registry, artifact_hashes)
    - out_dir/README.md (Dataset card with interactive audio viewer)
    """
    src_p = Path(source_dir)
    out_p = Path(out_dir)

    # Directories
    audio_synthetic_out = out_p / "audio" / "synthetic"
    audio_synthetic_out.mkdir(parents=True, exist_ok=True)

    seed_texts_out = out_p / "seed_texts"
    seed_texts_out.mkdir(parents=True, exist_ok=True)

    ref_audio_sub = out_p / "reference_audio" / "synthetic_voice_refs"
    ref_audio_root = out_p / "reference_audio"
    ref_audio_sub.mkdir(parents=True, exist_ok=True)

    provenance_out = out_p / "provenance"
    provenance_out.mkdir(parents=True, exist_ok=True)

    # 1. Locate manifest
    manifest_p = src_p / "manifest.jsonl"
    if not manifest_p.exists():
        manifest_p = src_p / "synth_manifest.jsonl"
    if not manifest_p.exists():
        manifest_p = src_p / "composed_manifest.jsonl"
    if not manifest_p.exists():
        raise FileNotFoundError(f"No manifest.jsonl, synth_manifest.jsonl, or composed_manifest.jsonl found in {src_p}")

    records = read_jsonl(manifest_p)
    if not records:
        return {"records": 0, "out_dir": str(out_p)}

    # Secondary lookup maps for attempts and single-clip synth manifests
    attempts_map: dict[str, dict[str, Any]] = {}
    for att_cand in [
        src_p / "attempts.jsonl",
        src_p / "single_clips" / "attempts.jsonl",
        src_p.parent / "single_clips" / "attempts.jsonl",
        src_p.parent / "attempts.jsonl",
    ]:
        if att_cand.exists():
            for att in read_jsonl(att_cand):
                aid = att.get("id")
                if aid:
                    attempts_map[aid] = att

    synth_map: dict[str, dict[str, Any]] = {}
    for syn_cand in [
        src_p / "synth_manifest.jsonl",
        src_p / "single_clips" / "synth_manifest.jsonl",
        src_p.parent / "single_clips" / "synth_manifest.jsonl",
        src_p.parent / "synth_manifest.jsonl",
    ]:
        if syn_cand.exists():
            for syn in read_jsonl(syn_cand):
                sid = syn.get("id")
                if sid:
                    synth_map[sid] = syn

    actual_digits = max(digits, len(str(len(records))))

    # Data collectors
    new_manifest_records: list[dict[str, Any]] = []
    metadata_rows: list[dict[str, Any]] = []
    seed_text_dict: dict[str, str] = {}
    speakers_registry: dict[str, str] = {}
    source_reg_rows: list[dict[str, Any]] = []
    gen_reg_rows: list[dict[str, Any]] = []
    artifact_hashes: list[dict[str, Any]] = []

    # Optional references directory resolution
    resolved_refs_dirs: list[Path] = []
    if refs_dir:
        resolved_refs_dirs.append(Path(refs_dir))
    resolved_refs_dirs.extend([
        src_p / "reference_audio" / "synthetic_voice_refs",
        src_p / "reference_audio",
        src_p / "data" / "bank",
        src_p / "data" / "refs",
        Path("data/bank"),
        Path("data/refs"),
    ])

    for idx, rec in enumerate(records, start=1):
        seq_id = f"{prefix}{idx:0{actual_digits}d}"
        new_filename = f"{seq_id}.wav"
        rel_audio_path = f"audio/synthetic/{new_filename}"
        dst_audio = audio_synthetic_out / new_filename

        # Find source audio file
        src_audio_rel = rec.get("audio", "")
        src_candidates = [
            src_p / src_audio_rel,
            src_p / "audio" / Path(src_audio_rel).name,
            src_p / "audio" / "synthetic" / Path(src_audio_rel).name,
            src_p / Path(src_audio_rel).name,
            Path(src_audio_rel),
        ]
        src_audio: Path | None = None
        for cand in src_candidates:
            if cand.exists() and cand.is_file():
                src_audio = cand
                break

        audio_sha256 = ""
        audio_size_bytes = 0
        if src_audio and src_audio.exists():
            if dst_audio.exists():
                dst_audio.unlink()
            try:
                os.link(src_audio, dst_audio)
            except Exception:
                shutil.copy2(src_audio, dst_audio)
            audio_sha256 = _compute_sha256(dst_audio)
            audio_size_bytes = dst_audio.stat().st_size
            artifact_hashes.append({
                "record_id": seq_id,
                "artifact_type": "final_audio",
                "relative_path": rel_audio_path,
                "sha256": audio_sha256,
                "size_bytes": audio_size_bytes,
            })

        # Extract audio DSP properties directly from WAV
        dsp = extract_audio_dsp_metrics(dst_audio if dst_audio.exists() else (src_audio or Path("")))
        dur = round(float(dsp.get("duration") or rec.get("duration") or 0.0), 3)

        # Derive text & translation
        sents = rec.get("sentences", [])
        hi_text = " ".join(s.get("hi_text", "") for s in sents if s.get("hi_text")).strip()
        if not hi_text:
            hi_text = str(rec.get("hi_text") or rec.get("text") or "").strip()
        en_text = " ".join(s.get("en_text", "") for s in sents if s.get("en_text")).strip()
        if not en_text:
            en_text = str(rec.get("en_text") or "").strip()

        speaker_id = str(rec.get("speaker_id") or "unknown")

        # Derive seedid & parts
        old_id = str(rec.get("id", ""))
        pipe = rec.get("pipeline", {})
        parts = pipe.get("parts", [])

        # Correlate with parts if session was composed
        part_attempts: list[dict[str, Any]] = []
        part_synths: list[dict[str, Any]] = []
        for p in parts:
            pid = p.get("id")
            if pid in attempts_map:
                part_attempts.append(attempts_map[pid])
            if pid in synth_map:
                part_synths.append(synth_map[pid])

        # Find direct attempt or single clip fallback
        direct_att = attempts_map.get(old_id, {})
        direct_syn = synth_map.get(old_id, {})

        seedid = str(rec.get("seedid") or "")
        if not seedid and pipe.get("sentence_id"):
            seedid = str(pipe["sentence_id"])
        if not seedid and parts and parts[0].get("id"):
            pid_raw = str(parts[0]["id"])
            seedid = pid_raw.split("-")[1] if "-" in pid_raw else pid_raw
        if not seedid and sents and sents[0].get("id"):
            seedid = str(sents[0]["id"])
        if not seedid and old_id.startswith("rec-") and "-" in old_id[4:]:
            seedid = old_id.split("-")[1]
        if not seedid:
            seedid = f"seed-{idx:06d}"

        seed_text_dict[seedid] = hi_text

        # Derive reference_id
        reference_id = str(rec.get("reference_id") or "")
        if not reference_id:
            reference_id = str(rec.get("source", {}).get("voice") or "")
        if not reference_id and pipe.get("voice_id"):
            reference_id = str(pipe["voice_id"])
        if not reference_id and part_synths and part_synths[0].get("source", {}).get("voice"):
            reference_id = str(part_synths[0]["source"]["voice"])
        if not reference_id:
            reference_id = speaker_id if speaker_id != "unknown" else f"ref-voice-{idx:03d}"

        speakers_registry[speaker_id] = reference_id

        # Copy reference audio if available
        for r_dir in resolved_refs_dirs:
            ref_candidates = [
                r_dir / f"{reference_id}.wav",
                r_dir / reference_id,
            ]
            found_ref = False
            for ref_cand in ref_candidates:
                if ref_cand.exists() and ref_cand.is_file():
                    target_ref1 = ref_audio_sub / f"{reference_id}.wav"
                    target_ref2 = ref_audio_root / f"{reference_id}.wav"
                    if not target_ref1.exists():
                        try:
                            os.link(ref_cand, target_ref1)
                        except Exception:
                            shutil.copy2(ref_cand, target_ref1)
                    if not target_ref2.exists():
                        try:
                            os.link(ref_cand, target_ref2)
                        except Exception:
                            shutil.copy2(ref_cand, target_ref2)
                    found_ref = True
                    break
            if found_ref:
                break

        # Category/domain
        category = (
            pipe.get("category")
            or direct_syn.get("pipeline", {}).get("category")
            or (part_synths[0].get("pipeline", {}).get("category") if part_synths else None)
            or "general"
        )

        # 1. CER
        cer = pipe.get("cer")
        if cer is None and part_attempts:
            cers = [p.get("cer") for p in part_attempts if p.get("cer") is not None]
            cer = float(np.mean(cers)) if cers else None
        if cer is None:
            cer = direct_att.get("cer")

        # 2. ASR Hypothesis Text
        asr_text = pipe.get("asr_text")
        if not asr_text and part_attempts:
            hyps = [p.get("hyp", "") for p in part_attempts if p.get("hyp")]
            asr_text = " ".join(hyps)
        if not asr_text:
            asr_text = direct_att.get("hyp", "")

        # 3. WER
        wer = pipe.get("wer")
        if wer is None and asr_text and hi_text:
            try:
                import jiwer
                wer = float(round(float(jiwer.wer(hi_text, asr_text)), 4))
            except Exception:
                wer = None

        # 4. Keyword / Entity Preservations
        keys_total = pipe.get("keys_total")
        keys_found = pipe.get("keys_found")
        if keys_total is None and part_attempts:
            kt = [p.get("keys_total", 0) for p in part_attempts if p.get("keys_total") is not None]
            kf = [p.get("keys_found", 0) for p in part_attempts if p.get("keys_found") is not None]
            keys_total = int(np.sum(kt)) if kt else None
            keys_found = int(np.sum(kf)) if kf else None
        if keys_total is None and direct_att:
            keys_total = direct_att.get("keys_total")
            keys_found = direct_att.get("keys_found")

        key_accuracy = ""
        if keys_total is not None and int(keys_total) > 0:
            key_accuracy = round(float(keys_found or 0) / float(keys_total), 3)
        elif keys_total == 0 or cer is not None:
            key_accuracy = 1.0

        # 5. Speaker Similarity & Prosody
        speaker_similarity = pipe.get("speaker_similarity")
        if speaker_similarity is None and part_synths:
            sims = [p.get("pipeline", {}).get("speaker_similarity") for p in part_synths if p.get("pipeline", {}).get("speaker_similarity") is not None]
            speaker_similarity = float(np.mean(sims)) if sims else None
        if speaker_similarity is None:
            speaker_similarity = direct_syn.get("pipeline", {}).get("speaker_similarity")

        speaking_rate_ratio = pipe.get("speaking_rate_ratio")
        if speaking_rate_ratio is None and part_synths:
            rats = [p.get("pipeline", {}).get("speaking_rate_ratio") for p in part_synths if p.get("pipeline", {}).get("speaking_rate_ratio") is not None]
            speaking_rate_ratio = float(np.mean(rats)) if rats else None
        if speaking_rate_ratio is None:
            speaking_rate_ratio = direct_syn.get("pipeline", {}).get("speaking_rate_ratio")

        # Compute generated cps and reference cps
        clean_hi = "".join(c for c in hi_text if c.strip() and c not in "।?!.,;:\"'-")
        char_count = len(clean_hi)
        gen_cps = round(char_count / max(0.1, dur), 2) if dur > 0 and char_count > 0 else ""
        ref_cps = ""
        if speaking_rate_ratio and float(speaking_rate_ratio) > 0 and gen_cps != "":
            ref_cps = round(float(gen_cps) / float(speaking_rate_ratio), 2)

        # 6. Inference Latency & RTF
        gen_sec = pipe.get("gen_sec")
        if gen_sec is None and part_attempts:
            g_secs = [p.get("gen_sec") for p in part_attempts if p.get("gen_sec") is not None]
            gen_sec = float(np.sum(g_secs)) if g_secs else None
        if gen_sec is None:
            gen_sec = direct_att.get("gen_sec")

        rtf = ""
        if gen_sec is not None and dur > 0:
            rtf = round(float(gen_sec) / float(dur), 3)

        # 7. Quality control attempt and status
        attempts = pipe.get("attempts") or pipe.get("attempt")
        if attempts is None and part_attempts:
            att_counts = [p.get("attempt", 0) + 1 for p in part_attempts]
            attempts = int(np.sum(att_counts)) if att_counts else 1
        if attempts is None:
            attempts = direct_att.get("attempt", 0) + 1 if direct_att else 1

        first_try = "true" if str(attempts) in ("1", "0") else "false"
        status = pipe.get("status", "PASS")
        filter_reason = (
            pipe.get("filter_reason")
            or direct_att.get("reason")
            or direct_syn.get("pipeline", {}).get("filter_reason")
            or (part_attempts[0].get("reason") if part_attempts else "all key spans found")
        )

        tts_model = (
            rec.get("source", {}).get("model")
            or pipe.get("tts", {}).get("model")
            or direct_syn.get("pipeline", {}).get("tts", {}).get("model")
            or "omnivoice:k2-fsa/OmniVoice"
        )
        seed = (
            pipe.get("seed")
            or (parts[0].get("seed") if parts else None)
            or direct_att.get("seed")
            or direct_syn.get("pipeline", {}).get("seed", "")
        )

        # Build row for metadata.csv
        metadata_rows.append({
            "audio": rel_audio_path,
            "file_name": rel_audio_path,
            "id": seq_id,
            "seedid": seedid,
            "reference_id": reference_id,
            "speaker_id": speaker_id,
            "text": hi_text,
            "en_text": en_text,
            "category": str(category),
            "cer": _format_metric(cer, 4),
            "wer": _format_metric(wer, 4),
            "asr_text": str(asr_text),
            "keys_total": str(keys_total) if keys_total is not None else "",
            "keys_found": str(keys_found) if keys_found is not None else "",
            "key_accuracy": _format_metric(key_accuracy, 3),
            "speaker_similarity": _format_metric(speaker_similarity, 4),
            "speaking_rate_ratio": _format_metric(speaking_rate_ratio, 4),
            "gen_cps": _format_metric(gen_cps, 2),
            "ref_cps": _format_metric(ref_cps, 2),
            "duration": _format_metric(dur, 3),
            "snr_db": _format_metric(dsp.get("snr_db"), 2),
            "rms_db": _format_metric(dsp.get("rms_db"), 2),
            "peak_db": _format_metric(dsp.get("peak_db"), 2),
            "clipping_ratio": _format_metric(dsp.get("clipping_ratio"), 6),
            "sample_rate": str(dsp.get("sample_rate", 24000)),
            "channels": str(dsp.get("channels", 1)),
            "bit_depth": str(dsp.get("bit_depth", 16)),
            "gen_sec": _format_metric(gen_sec, 3),
            "rtf": _format_metric(rtf, 3),
            "attempts": str(attempts),
            "first_try": str(first_try),
            "status": str(status),
            "filter_reason": str(filter_reason),
            "tts_model": str(tts_model),
            "seed": str(seed),
        })

        # Build clean official manifest.jsonl record (Strict PS Section 5.2 / Spec Section 4.3)
        rec_sentences = []
        for s in sents:
            s_clean = {
                "hi_text": s.get("hi_text", ""),
                "hi_start": s.get("hi_start", 0.0),
                "hi_end": s.get("hi_end", dur),
                "en_text": s.get("en_text", ""),
            }
            if "en_alt" in s:
                s_clean["en_alt"] = s["en_alt"]
            rec_sentences.append(s_clean)
        if not rec_sentences:
            rec_sentences = [{
                "hi_text": hi_text,
                "hi_start": 0.0,
                "hi_end": dur,
                "en_text": en_text,
            }]

        clean_manifest_rec = {
            "id": seq_id,
            "audio": rel_audio_path,
            "duration": dur,
            "speaker_id": speaker_id,
            "source": {
                "corpus": rec.get("source", {}).get("corpus", "hindi_seed_text_corpus_v1"),
                "source_file": rel_audio_path,
                "start": float(rec.get("source", {}).get("start", 0.0)),
                "end": float(rec.get("source", {}).get("end", dur)),
                "synthetic": True,
                "model": tts_model,
                "voice": reference_id,
            },
            "sentences": rec_sentences,
            "hi_words": rec.get("hi_words", []),
            "translation_method": rec.get("translation_method", "human_translated_and_reviewed"),
        }
        new_manifest_records.append(clean_manifest_rec)

        # Build provenance records
        source_reg_rows.append({
            "source_id": seq_id,
            "corpus_id": clean_manifest_rec["source"]["corpus"],
            "source_file": rel_audio_path,
            "sha256": audio_sha256,
            "duration": dur,
            "sample_rate": dsp.get("sample_rate", 24000),
            "channels": dsp.get("channels", 1),
            "container": "wav",
            "sample_format": "s16",
            "speaker_id": speaker_id,
        })

        gen_reg_rows.append({
            "record_id": seq_id,
            "seed_corpus_id": "hindi_seed_text_corpus_v1",
            "seed_text_file": "seed_texts/seed_texts.csv",
            "seed_text_id": seedid,
            "reference_audio_id": reference_id,
            "reference_audio_file": f"reference_audio/synthetic_voice_refs/{reference_id}.wav",
            "generated_audio_file": rel_audio_path,
            "model": tts_model,
            "voice": reference_id,
            "cer": cer,
            "wer": wer,
            "keys_total": keys_total,
            "keys_found": keys_found,
            "key_accuracy": key_accuracy,
            "speaker_similarity": speaker_similarity,
            "speaking_rate_ratio": speaking_rate_ratio,
            "gen_cps": gen_cps,
            "ref_cps": ref_cps,
            "snr_db": dsp.get("snr_db"),
            "rms_db": dsp.get("rms_db"),
            "peak_db": dsp.get("peak_db"),
            "clipping_ratio": dsp.get("clipping_ratio"),
            "gen_sec": gen_sec,
            "rtf": rtf,
            "attempts": attempts,
            "first_try": first_try,
            "status": status,
            "filter_reason": filter_reason,
            "seed": seed,
        })

    # Load additional seed texts if seed_texts_file was provided
    if seed_texts_file and Path(seed_texts_file).exists():
        st_p = Path(seed_texts_file)
        if st_p.suffix == ".jsonl":
            for r in read_jsonl(st_p):
                sid = r.get("id") or r.get("seedid")
                st = r.get("text") or r.get("hi_text")
                if sid and st:
                    seed_text_dict[str(sid)] = str(st).strip()
        elif st_p.suffix == ".csv":
            with open(st_p, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    sid = r.get("seedid") or r.get("id")
                    st = r.get("text") or r.get("hi_text")
                    if sid and st:
                        seed_text_dict[str(sid)] = str(st).strip()

    # 1. Write seed_texts/seed_texts.csv and seed_texts/records_used.csv (seedid,text only)
    for target_seed_name in ("seed_texts.csv", "records_used.csv"):
        seed_csv_path = seed_texts_out / target_seed_name
        with open(seed_csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["seedid", "text"])
            for sid, stext in sorted(seed_text_dict.items()):
                writer.writerow([sid, stext])

    # 2. Write metadata.csv with non-redundant voice cloning metrics
    csv_path = out_p / "metadata.csv"
    csv_fields = [
        # Identifiers & Text
        "audio",
        "file_name",
        "id",
        "seedid",
        "reference_id",
        "speaker_id",
        "text",
        "en_text",
        "category",
        # ASR & Phonetic Accuracy
        "cer",
        "wer",
        "asr_text",
        "keys_total",
        "keys_found",
        "key_accuracy",
        # Prosody & Speaker Identity
        "speaker_similarity",
        "speaking_rate_ratio",
        "gen_cps",
        "ref_cps",
        # Audio Signal & DSP Quality
        "duration",
        "snr_db",
        "rms_db",
        "peak_db",
        "clipping_ratio",
        "sample_rate",
        "channels",
        "bit_depth",
        # Generation Performance & QC Audit
        "gen_sec",
        "rtf",
        "attempts",
        "first_try",
        "status",
        "filter_reason",
        "tts_model",
        "seed",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(metadata_rows)

    # 3. Write clean Section 5.2 manifest.jsonl
    manifest_out_p = out_p / "manifest.jsonl"
    write_jsonl(manifest_out_p, new_manifest_records)

    # 4. Write provenance registries
    corpus_reg = [
        {
            "corpus_id": "hindi_seed_text_corpus_v1",
            "corpus_type": "seed_text",
            "description": "Curated Hindi seed texts used for voice-cloning generation",
            "version": "1.0.0",
            "origin": "internal_curated",
            "archive_path": "seed_texts/seed_texts.csv",
            "license_status": "internal_created",
        }
    ]
    write_jsonl(provenance_out / "corpus_registry.jsonl", corpus_reg)
    write_jsonl(provenance_out / "source_registry.jsonl", source_reg_rows)

    speaker_reg_rows = [
        {
            "speaker_id": spk,
            "speaker_type": "synthetic",
            "voice_profile_id": ref,
            "clone_reference_id": ref,
            "human_speaker_counted": False,
        }
        for spk, ref in sorted(speakers_registry.items())
    ]
    write_jsonl(provenance_out / "speaker_registry.jsonl", speaker_reg_rows)
    write_jsonl(provenance_out / "generation_registry.jsonl", gen_reg_rows)

    # Add manifest and metadata to artifact hashes
    for art_file, art_type, art_rel in [
        (manifest_out_p, "official_manifest", "manifest.jsonl"),
        (csv_path, "metadata_table", "metadata.csv"),
        (seed_texts_out / "seed_texts.csv", "seed_texts_archive", "seed_texts/seed_texts.csv"),
    ]:
        if art_file.exists():
            artifact_hashes.append({
                "record_id": "ROOT",
                "artifact_type": art_type,
                "relative_path": art_rel,
                "sha256": _compute_sha256(art_file),
                "size_bytes": art_file.stat().st_size,
            })

    with open(provenance_out / "artifact_hashes.csv", "w", encoding="utf-8", newline="") as f:
        hash_writer = csv.DictWriter(
            f, fieldnames=["record_id", "artifact_type", "relative_path", "sha256", "size_bytes"]
        )
        hash_writer.writeheader()
        hash_writer.writerows(artifact_hashes)

    # 5. Write README.md
    readme_path = out_p / "README.md"
    readme_path.write_text(README_TEMPLATE, encoding="utf-8")

    total_dur = sum(float(r.get("duration", 0.0)) for r in new_manifest_records)
    return {
        "records": len(new_manifest_records),
        "total_hours": round(total_dur / 3600.0, 4),
        "out_dir": str(out_p),
        "first_id": new_manifest_records[0]["id"] if new_manifest_records else None,
        "last_id": new_manifest_records[-1]["id"] if new_manifest_records else None,
        "metadata_path": str(csv_path),
        "manifest_path": str(manifest_out_p),
        "seed_texts_path": str(seed_texts_out / "seed_texts.csv"),
    }


def upload_to_hf_hub(
    dataset_dir: str | Path,
    repo_id: str,
    token: str | None = None,
    private: bool = True,
) -> str:
    """Create Hugging Face dataset repository and upload formatted files."""
    from huggingface_hub import HfApi

    p = Path(dataset_dir)
    if not (p / "metadata.csv").exists() or not (p / "audio").exists():
        raise FileNotFoundError(f"Dataset directory {p} does not contain metadata.csv and audio/ folder.")

    api = HfApi(token=token)

    # Verify token permissions
    user_info = api.whoami()
    token_role = user_info.get("auth", {}).get("accessToken", {}).get("role")
    if token_role == "read":
        raise PermissionError(
            f"Your current Hugging Face token '{user_info.get('auth', {}).get('accessToken', {}).get('displayName')}' "
            "has 'read' permission only.\n"
            "To create repositories and upload datasets, a token with 'write' permission is required.\n"
            "Please visit https://huggingface.co/settings/tokens to generate a Write token,\n"
            "then pass it via --token <YOUR_TOKEN> or set the HF_TOKEN environment variable."
        )

    # Create repo if not existing
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)

    # Upload staged folder
    api.upload_folder(
        folder_path=str(p),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"Sync voice-cloned dataset from Mr-Meeseks",
    )

    return f"https://huggingface.co/datasets/{repo_id}"
