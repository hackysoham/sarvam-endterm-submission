"""Download audio from the Hugging Face dataset repos listed in hf_sources.json.

Supports:
1. File-based snapshot sources (e.g. a private voice-cloning dataset, `HF_VOICES_REPO`).
2. Parquet-based datasets (e.g. a scraped-audio dataset, `HF_SCRAPED_REPO`) reading audio structs directly.
3. Voices-Store datasets (e.g. `HF_VOICES_STORE_REPO`) pulling audio, metadata, and full provenance.

Files land in data/<name>_<stem>.<ext>, data/<name>_<subset>_<uid>.wav, or
isolated data/manual/audio/manual/... preserving repo paths, and provenance
is appended to data/dataset_manifest.json (or custom --manifest).

usage: uv run python scripts/fetch_hf_audio.py [--source NAME] [--repo ID] [--limit N] [--subset SUBSET] [--out DIR] [--manifest PATH]
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import io
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import soundfile as sf
from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None

load_dotenv()

AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus"}
REGISTRY = Path("hf_sources.json")
MANIFEST = Path("data/dataset_manifest.json")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("fetch_hf_audio")


def map_corpus(label: str | None, mapping: dict | None) -> str | None:
    """Rename an upstream corpus label using exact or glob keys from hf_sources.json."""
    if not label or not mapping:
        return label
    for pattern, new in mapping.items():
        if fnmatch.fnmatchcase(label, pattern):
            return new
    return label


def sanitize_json_value(v):
    """Ensure all values can be cleanly serialized to standard JSON."""
    if v is None:
        return None
    if isinstance(v, (bytes, bytearray)):
        return None
    if isinstance(v, float):
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(v, (int, str, bool)):
        return v
    if hasattr(v, "item"):
        val = v.item()
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return None
        return val
    if hasattr(v, "isoformat"):
        return v.isoformat()
    if isinstance(v, dict):
        return {str(k): sanitize_json_value(sub_v) for k, sub_v in v.items() if k != "bytes"}
    if isinstance(v, (list, tuple)):
        return [sanitize_json_value(item) for item in v]
    return str(v)


def detect_audio_format(audio_bytes: bytes) -> str:
    """Detect audio extension from magic bytes."""
    if audio_bytes.startswith(b"RIFF"):
        return ".wav"
    if (
        audio_bytes.startswith(b"ID3")
        or audio_bytes.startswith(b"\xff\xfb")
        or audio_bytes.startswith(b"\xff\xf3")
        or audio_bytes.startswith(b"\xff\xf2")
    ):
        return ".mp3"
    if audio_bytes.startswith(b"fLaC"):
        return ".flac"
    if audio_bytes.startswith(b"OggS"):
        return ".ogg"
    if audio_bytes.startswith(b"ftyp") or (len(audio_bytes) >= 8 and audio_bytes[4:8] == b"ftyp"):
        return ".m4a"
    return ".wav"


def save_audio_bytes(audio_bytes: bytes, dst_wav: Path) -> Path:
    """Save audio bytes to dst_wav. If not WAV, decode/transcode to WAV."""
    if dst_wav.exists() and dst_wav.stat().st_size > 0:
        return dst_wav

    ext = detect_audio_format(audio_bytes)
    dst_wav.parent.mkdir(parents=True, exist_ok=True)

    if ext == ".wav":
        dst_wav.write_bytes(audio_bytes)
        return dst_wav

    # Decode other audio formats to WAV
    try:
        data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        sf.write(str(dst_wav), data, sr, subtype="PCM_16")
        return dst_wav
    except Exception as err:
        log.debug("soundfile failed to decode %s: %s; trying ffmpeg/av", ext, err)

    tmp_path = dst_wav.with_suffix(ext)
    tmp_path.write_bytes(audio_bytes)
    try:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            cmd = [
                ffmpeg_bin, "-y", "-v", "error", "-i", str(tmp_path),
                "-acodec", "pcm_s16le", "-ar", "24000", "-ac", "1",
                str(dst_wav),
            ]
            res = subprocess.run(cmd, capture_output=True)
            if res.returncode == 0 and dst_wav.exists() and dst_wav.stat().st_size > 0:
                return dst_wav

        try:
            import av
            container = av.open(str(tmp_path))
            audio_stream = next((s for s in container.streams if s.type == "audio"), None)
            if audio_stream:
                resampler = av.AudioResampler(format="s16", layout="mono", rate=24000)
                frames = []
                for packet in container.demux(audio_stream):
                    for frame in packet.decode():
                        resampled = resampler.resample(frame)
                        frames.append(resampled.to_ndarray())
                if frames:
                    import numpy as np
                    data = np.concatenate(frames, axis=1)
                    sf.write(str(dst_wav), data.T, 24000, subtype="PCM_16")
                    return dst_wav
        except Exception:
            pass

        # Final fallback: write raw bytes
        dst_wav.write_bytes(audio_bytes)
        return dst_wav
    finally:
        if tmp_path.exists() and tmp_path != dst_wav:
            tmp_path.unlink(missing_ok=True)


def fetch_source(src: dict, out_dir: Path, limit: int | None, token: str | None = None) -> list[dict]:
    token = token or src.get("token") or os.getenv("HF_READ_TOKEN") or os.getenv("HF_TOKEN") or None
    api = HfApi(token=token)
    repo_id = src["repo_id"]
    name = src["name"]
    revision = src.get("revision")
    if not revision:
        try:
            revision = api.dataset_info(repo_id).sha  # pin the commit
        except Exception:
            revision = None
    log.info("%s: %s @ %s", name, repo_id, revision)

    prefix = src.get("audio_prefix") or ""
    files = sorted(
        f for f in api.list_repo_files(repo_id, repo_type="dataset", revision=revision)
        if f.startswith(prefix) and Path(f).suffix.lower() in AUDIO_EXT
    )
    if limit:
        files = files[:limit]
    log.info("%s: %d audio files to fetch", name, len(files))

    # The repo's own manifest.jsonl (if any): reference Hindi text for WER/CER and,
    # for synthetic sets, the §5.2 provenance (text corpus, TTS model, voice, speaker).
    meta: dict[str, dict] = {}
    try:
        mp = hf_hub_download(repo_id, "manifest.jsonl", repo_type="dataset", revision=revision, token=token)
        for line in Path(mp).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                meta[r.get("audio", "")] = r
    except Exception:
        log.info("%s: no manifest.jsonl, so no reference text or upstream provenance", name)

    # Local names: <name>_<stem>, or <name>_<sub__dir__stem> if stems would collide.
    stems = [Path(f).stem for f in files]
    flat = len(set(stems)) != len(stems)

    def local_name(rel: str) -> str:
        p = Path(rel)
        base = rel[len(prefix):].lstrip("/\\") if flat else p.name
        return f"{name}_{Path(base).with_suffix('').as_posix().replace('/', '__')}{p.suffix.lower()}"

    todo = [rel for rel in files if not (out_dir / local_name(rel)).exists()]
    tmp = out_dir / ".hf_tmp" / name
    if todo:
        # One snapshot call fetches in parallel; far faster than one request per file.
        for c0 in range(0, len(todo), 500):
            chunk = todo[c0 : c0 + 500]
            snapshot_download(repo_id, repo_type="dataset", revision=revision,
                              token=token, allow_patterns=chunk, local_dir=tmp, max_workers=8)
            for rel in chunk:
                shutil.move(str(tmp / rel), out_dir / local_name(rel))
            log.info("%s: downloaded %d/%d", name, min(c0 + 500, len(todo)), len(todo))

    entries: list[dict] = []
    for rel in files:
        dst = out_dir / local_name(rel)
        dur = round(sf.info(str(dst)).duration, 2)
        up = meta.get(rel) or {}
        up_src = up.get("source") if isinstance(up.get("source"), dict) else {}
        ref = " ".join(s_.get("hi_text", "") for s_ in up.get("sentences", [])).strip() or None
        synthetic = bool(up_src.get("synthetic", src.get("synthetic", False)))
        entries.append({
            "clip": dst.name,
            "dataset": name,
            "style": "synthetic" if synthetic else "natural",
            "duration": dur,
            "slice_start": float(up_src.get("start", 0.0)) if not synthetic else 0.0,
            "slice_end": float(up_src.get("end", dur)) if not synthetic else dur,
            "synthetic": synthetic,
            # §5.2: for synthetic Hindi, corpus = where the TEXT came from, source_file =
            # the generated audio file, plus the generating model and voice.
            # corpus_map (hf_sources.json) renames upstream labels; keys may be globs ("llm:*").
            "corpus": map_corpus(up_src.get("corpus"), src.get("corpus_map")) or src.get("corpus") or name,
            "model": up_src.get("model") or src.get("model"),
            "voice": up_src.get("voice") or src.get("voice"),
            "speaker_id": up.get("speaker_id"),
            "reference_text": ref,
            "source_file": f"hf://datasets/{repo_id}@{revision}/{rel}",
        })
    shutil.rmtree(tmp, ignore_errors=True)
    return entries


def fetch_parquet_source(
    src: dict,
    out_dir: Path,
    limit: int | None,
    subset_filter: list[str] | None = None,
    token: str | None = None,
) -> list[dict]:
    if pq is None:
        raise ImportError("pyarrow is required for parquet dataset sources. Please install pyarrow.")

    token = (
        token
        or src.get("token")
        or os.getenv("HF_READ_TOKEN")
        or os.getenv("HF_TOKEN")
        or (os.environ.get("HF_READ_TOKEN", "") if src.get("name") == "public_scraped" else None)
    )
    api = HfApi(token=token)
    repo_id = src["repo_id"]
    name = src["name"]
    audio_col = src.get("audio_col", "audio")
    uid_col = src.get("uid_col", "uid")
    synthetic = bool(src.get("synthetic", False))
    style = "synthetic" if synthetic else "natural"

    revision = src.get("revision")
    if not revision:
        try:
            revision = api.dataset_info(repo_id).sha
        except Exception:
            revision = None
    log.info("%s: parquet repo %s @ %s", name, repo_id, revision)

    all_files = api.list_repo_files(repo_id, repo_type="dataset", revision=revision)
    parquet_files = [f for f in all_files if f.endswith(".parquet") and not f.startswith("metadata/")]

    configured_subsets = src.get("subsets")
    if subset_filter:
        if configured_subsets:
            target_subsets = [s for s in configured_subsets if s in subset_filter]
        else:
            target_subsets = subset_filter
    else:
        target_subsets = configured_subsets

    # Group parquet files by subset
    subset_to_files: dict[str, list[str]] = {}
    if target_subsets:
        for sub in target_subsets:
            matching = [
                f for f in parquet_files
                if f.startswith(f"data/{sub}/")
                or f.startswith(f"{sub}/")
                or f"/{sub}/" in f
                or Path(f).stem == sub
            ]
            matching.sort()
            if matching:
                subset_to_files[sub] = matching
            else:
                log.warning("%s: no parquet files found matching subset '%s'", name, sub)
    else:
        for f in parquet_files:
            parts = Path(f).parts
            if len(parts) >= 2 and parts[0] == "data":
                sub = parts[1]
            elif len(parts) >= 2:
                sub = parts[0]
            else:
                sub = Path(f).stem
            subset_to_files.setdefault(sub, []).append(f)
        for sub in subset_to_files:
            subset_to_files[sub].sort()

    log.info("%s: found %d subset(s) to process", name, len(subset_to_files))

    entries: list[dict] = []
    metadata_cache: dict[str, dict] = {}
    out_dir.mkdir(parents=True, exist_ok=True)

    stop_fetching = False
    for subset, file_list in subset_to_files.items():
        if stop_fetching:
            break
        log.info("%s [%s]: %d shard(s)", name, subset, len(file_list))
        for rel_parquet in file_list:
            if stop_fetching:
                break
            log.info("%s [%s]: reading shard %s", name, subset, rel_parquet)
            local_parquet = hf_hub_download(
                repo_id=repo_id,
                filename=rel_parquet,
                repo_type="dataset",
                revision=revision,
                token=token,
            )

            pf = pq.ParquetFile(local_parquet)
            for batch in pf.iter_batches(batch_size=64):
                rows = batch.to_pylist()
                for row in rows:
                    if limit is not None and len(entries) >= limit:
                        stop_fetching = True
                        break

                    uid = row.get(uid_col)
                    if uid is None:
                        uid = row.get("id") or row.get("source_row_index") or len(entries)
                    uid_str = str(uid)
                    safe_uid = "".join(c for c in uid_str if c.isalnum() or c in ("-", "_", "."))
                    safe_subset = str(subset).replace("/", "_").replace("\\", "_")

                    audio_val = row.get(audio_col)
                    if isinstance(audio_val, dict):
                        audio_bytes = audio_val.get("bytes")
                    elif isinstance(audio_val, (bytes, bytearray)):
                        audio_bytes = bytes(audio_val)
                    else:
                        audio_bytes = None

                    dst_name = f"{name}_{safe_subset}_{safe_uid}.wav"
                    dst = out_dir / dst_name

                    if (not audio_bytes or len(audio_bytes) == 0) and (not dst.exists() or dst.stat().st_size == 0):
                        log.warning("%s: row %s has no audio bytes and dst does not exist or is empty, skipping", name, uid_str)
                        continue

                    if audio_bytes and len(audio_bytes) > 0:
                        save_audio_bytes(audio_bytes, dst)

                    # Determine duration safely against nulls, NaNs, and Infs
                    dur = None
                    for dur_key in ("duration_sec", "decoded_duration_sec", "duration"):
                        raw_d = row.get(dur_key)
                        if raw_d is not None:
                            try:
                                v = float(raw_d)
                                if not math.isnan(v) and not math.isinf(v) and v > 0:
                                    dur = round(v, 2)
                                    break
                            except (ValueError, TypeError):
                                pass
                    if dur is None or dur <= 0 or math.isnan(dur) or math.isinf(dur):
                        try:
                            dur = round(sf.info(str(dst)).duration, 2)
                        except Exception:
                            dur = 0.0

                    try:
                        raw_s = row.get("source_start", 0.0)
                        slice_start = float(raw_s) if raw_s is not None else 0.0
                        if math.isnan(slice_start) or math.isinf(slice_start):
                            slice_start = 0.0
                    except (ValueError, TypeError):
                        slice_start = 0.0

                    try:
                        raw_e = row.get("source_end", dur)
                        slice_end = float(raw_e) if raw_e is not None else dur
                        if math.isnan(slice_end) or math.isinf(slice_end):
                            slice_end = dur
                    except (ValueError, TypeError):
                        slice_end = dur

                    corpus_raw = subset or row.get("dataset_id") or name
                    corpus = map_corpus(corpus_raw, src.get("corpus_map")) or corpus_raw

                    speaker_id = row.get("speaker_id") or row.get("upstream_speaker_id") or None
                    if speaker_id is not None:
                        speaker_id = str(speaker_id)

                    ref_text = (
                        row.get("transcript_punct")
                        or row.get("transcript_raw")
                        or row.get("text")
                        or ""
                    ).strip() or None

                    src_file = (
                        row.get("source_file")
                        or row.get("audio_path")
                        or f"hf://datasets/{repo_id}/{subset}/{uid_str}"
                    )

                    raw_meta: dict = {}
                    for col_name, val in row.items():
                        if col_name == audio_col:
                            if isinstance(val, dict):
                                raw_meta[col_name] = {k: v for k, v in val.items() if k != "bytes"}
                            else:
                                raw_meta[col_name] = str(val)
                        elif isinstance(val, (bytes, bytearray)):
                            continue
                        else:
                            raw_meta[col_name] = sanitize_json_value(val)

                    metadata_cache[dst.name] = raw_meta
                    metadata_cache[uid_str] = raw_meta

                    entry = {
                        "clip": dst.name,
                        "dataset": name,
                        "subset": subset,
                        "uid": uid_str,
                        "style": style,
                        "duration": dur,
                        "slice_start": slice_start,
                        "slice_end": slice_end,
                        "synthetic": synthetic,
                        "corpus": corpus,
                        "speaker_id": speaker_id,
                        "reference_text": ref_text,
                        "source_file": src_file,
                        "raw_metadata": raw_meta,
                    }
                    entries.append(entry)

                del rows

            # Clean up PyArrow memory and flush intermediate cache per shard
            del pf
            import gc
            gc.collect()

            cache_path = out_dir / "scraped_metadata_cache.json"
            cache_data = {}
            if cache_path.exists():
                try:
                    cache_data = json.loads(cache_path.read_text(encoding="utf-8"))
                except Exception:
                    pass
            cache_data.update(metadata_cache)
            cache_path.write_text(json.dumps(cache_data, indent=2, ensure_ascii=False), encoding="utf-8")

    cache_path = out_dir / "scraped_metadata_cache.json"
    cache_data = {}
    if cache_path.exists():
        try:
            cache_data = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception as e:
            log.warning("Could not read existing cache %s: %s", cache_path, e)
    cache_data.update(metadata_cache)
    cache_path.write_text(json.dumps(cache_data, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("%s: saved metadata cache (%d keys) to %s", name, len(cache_data), cache_path)

    return entries


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a local file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def check_artifact_hash(path: Path, expected_info: dict | None, kind_label: str) -> bool:
    """Check SHA-256 and byte size against expected values from artifact_hashes.csv."""
    if not path.exists():
        log.warning("File missing for hash verification (%s): %s", kind_label, path)
        return False
    actual_sha = compute_file_sha256(path)
    actual_bytes = path.stat().st_size
    if not expected_info:
        log.debug("No recorded hash in artifact_hashes.csv for %s (%s)", path.name, kind_label)
        return True
    exp_sha = expected_info.get("sha256", "").strip().lower()
    exp_bytes = expected_info.get("bytes")
    mismatch = False
    if exp_sha and actual_sha.lower() != exp_sha:
        log.warning("SHA-256 mismatch for %s (%s): expected %s, got %s", path.name, kind_label, exp_sha, actual_sha)
        mismatch = True
    if exp_bytes is not None and exp_bytes > 0 and actual_bytes != exp_bytes:
        log.warning("Byte size mismatch for %s (%s): expected %d, got %d", path.name, kind_label, exp_bytes, actual_bytes)
        mismatch = True
    return not mismatch


def fetch_voices_store_source(
    src: dict,
    out_dir: Path,
    limit: int | None = None,
    revision: str | None = None,
    token: str | None = None,
    manifest_path: Path | None = None,
) -> list[dict]:
    """Fetch audio clips and complete provenance & metadata from Voices-Store dataset."""
    token = (
        token
        or src.get("token")
        or os.getenv("HF_VOICES_STORE_TOKEN")
        or os.getenv("HF_READ_TOKEN")
        or os.getenv("HF_TOKEN")
        or None
    )
    api = HfApi(token=token)
    repo_id = src["repo_id"]
    name = src.get("name", "voices_store")
    corpus = src.get("corpus", "manual_volunteer_collection_v1")
    synthetic = bool(src.get("synthetic", False))
    revision = revision or src.get("revision")
    if not revision:
        try:
            revision = api.dataset_info(repo_id).sha
        except Exception:
            revision = None
    log.info("%s: voices_store repo %s @ %s", name, repo_id, revision)

    prefix = src.get("audio_prefix", "audio/")
    all_repo_files = api.list_repo_files(repo_id, repo_type="dataset", revision=revision)
    audio_files = sorted(
        f for f in all_repo_files
        if f.startswith(prefix) and Path(f).suffix.lower() in AUDIO_EXT
    )
    if limit is not None:
        audio_files = audio_files[:limit]
    log.info("%s: %d audio files selected to fetch", name, len(audio_files))

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download audio files preserving relative paths (out_dir / rel)
    todo = [rel for rel in audio_files if not (out_dir / rel).exists() or (out_dir / rel).stat().st_size == 0]
    if todo:
        for c0 in range(0, len(todo), 500):
            chunk = todo[c0 : c0 + 500]
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                revision=revision,
                token=token,
                allow_patterns=chunk,
                local_dir=out_dir,
                max_workers=8,
            )
            log.info("%s: downloaded %d/%d audio files", name, min(c0 + 500, len(todo)), len(todo))
        shutil.rmtree(out_dir / ".cache", ignore_errors=True)

    # 2. Download upstream metadata and provenance files into hidden dot-folder out_dir / ".upstream"
    upstream_dir = out_dir / ".upstream"
    upstream_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        token=token,
        allow_patterns=[
            "manifest.jsonl",
            "metadata.csv",
            "provenance/*",
            "meta/*",
            "annotations/*",
        ],
        local_dir=upstream_dir,
        max_workers=8,
    )
    shutil.rmtree(upstream_dir / ".cache", ignore_errors=True)

    # 3. Parse upstream metadata and provenance
    csv_rows_list: list[dict] = []
    csv_rows_by_id: dict[str, dict] = {}
    csv_path = upstream_dir / "metadata.csv"
    if csv_path.exists():
        with open(csv_path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                csv_rows_list.append(row)
                rid = row.get("record_id")
                if rid:
                    csv_rows_by_id[rid] = row

    up_manifest_by_id: dict[str, dict] = {}
    up_manifest_by_audio: dict[str, dict] = {}
    man_path = upstream_dir / "manifest.jsonl"
    if man_path.exists():
        with open(man_path, mode="r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        obj = json.loads(line)
                        if "id" in obj:
                            up_manifest_by_id[obj["id"]] = obj
                        if "audio" in obj:
                            up_manifest_by_audio[obj["audio"]] = obj
                    except Exception:
                        pass

    source_reg_by_id: dict[str, dict] = {}
    source_reg_by_file: dict[str, dict] = {}
    src_reg_path = upstream_dir / "provenance" / "source_registry.jsonl"
    if src_reg_path.exists():
        with open(src_reg_path, mode="r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        obj = json.loads(line)
                        sid = obj.get("recording_session_id") or obj.get("source_id")
                        if sid:
                            source_reg_by_id[sid] = obj
                            if sid.startswith("src-man-"):
                                source_reg_by_id[sid.replace("src-man-", "rec-man-")] = obj
                        if "source_file" in obj:
                            source_reg_by_file[obj["source_file"]] = obj
                    except Exception:
                        pass

    proc_run_by_id: dict[str, dict] = {}
    proc_path = upstream_dir / "provenance" / "processing_runs.jsonl"
    if proc_path.exists():
        with open(proc_path, mode="r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        obj = json.loads(line)
                        rid = obj.get("record_id")
                        if rid:
                            proc_run_by_id[rid] = obj
                    except Exception:
                        pass

    spk_reg_list: list[dict] = []
    spk_path = upstream_dir / "provenance" / "speaker_registry.jsonl"
    if spk_path.exists():
        with open(spk_path, mode="r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        spk_reg_list.append(json.loads(line))
                    except Exception:
                        pass

    # Match speaker_registry.jsonl row-for-row with metadata.csv, resolving state conflicts
    spk_reg_by_rec_id: dict[str, dict] = {}
    for i, csv_row in enumerate(csv_rows_list):
        rid = csv_row.get("record_id")
        if not rid:
            continue
        spk_id = csv_row.get("speaker_id")
        csv_state = csv_row.get("state")
        matched_spk: dict | None = None

        if i < len(spk_reg_list):
            candidate = spk_reg_list[i]
            if candidate.get("speaker_id") == spk_id:
                matched_spk = dict(candidate)

        if matched_spk is None and spk_id:
            for candidate in spk_reg_list:
                if candidate.get("speaker_id") == spk_id and candidate.get("state") == csv_state:
                    matched_spk = dict(candidate)
                    break

        if matched_spk is None and spk_id:
            for candidate in spk_reg_list:
                if candidate.get("speaker_id") == spk_id:
                    matched_spk = dict(candidate)
                    break

        if matched_spk is None:
            matched_spk = {}

        if csv_state and matched_spk.get("state") != csv_state:
            matched_spk["state"] = csv_state

        spk_reg_by_rec_id[rid] = matched_spk

    # Parse artifact_hashes.csv
    hashes_by_path: dict[str, dict] = {}
    hashes_by_rec_kind: dict[tuple[str, str], dict] = {}
    hash_csv_path = upstream_dir / "provenance" / "artifact_hashes.csv"
    if hash_csv_path.exists():
        with open(hash_csv_path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                art_path = (row.get("artifact_path") or "").strip()
                rid = (row.get("record_id") or "").strip()
                kind = (row.get("kind") or "").strip()
                try:
                    b_size = int(row.get("bytes", 0))
                except (ValueError, TypeError):
                    b_size = None
                info = {
                    "sha256": (row.get("sha256") or "").strip().lower(),
                    "bytes": b_size,
                    "kind": kind,
                    "record_id": rid,
                }
                if art_path:
                    hashes_by_path[art_path] = info
                if rid and kind:
                    hashes_by_rec_kind[(rid, kind)] = info

    # 4. Join metadata, verify hashes, and generate entries
    entries: list[dict] = []
    records_by_id: dict[str, dict] = {}
    records_by_rel: dict[str, dict] = {}

    for rel in audio_files:
        dst = out_dir / rel
        rid = dst.stem  # exact rec-man-<hex>

        meta_path = upstream_dir / "meta" / f"{rid}.json"
        ann_path = upstream_dir / "annotations" / "transcripts" / f"{rid}.json"

        meta_obj = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        ann_obj = json.loads(ann_path.read_text(encoding="utf-8")) if ann_path.exists() else {}
        csv_row = csv_rows_by_id.get(rid, {})
        up_man = up_manifest_by_id.get(rid) or up_manifest_by_audio.get(rel, {})
        src_reg = source_reg_by_id.get(rid) or source_reg_by_file.get(rel, {})
        proc_run = proc_run_by_id.get(rid, {})
        spk_reg = spk_reg_by_rec_id.get(rid, {})

        # SHA-256 and byte size verification
        expected_audio = hashes_by_path.get(rel) or hashes_by_rec_kind.get((rid, "final_audio"))
        v_audio = check_artifact_hash(dst, expected_audio, "final_audio")

        meta_rel = f"meta/{rid}.json"
        expected_meta = hashes_by_path.get(meta_rel) or hashes_by_rec_kind.get((rid, "record_metadata"))
        v_meta = check_artifact_hash(meta_path, expected_meta, "record_metadata")

        ann_rel = f"annotations/transcripts/{rid}.json"
        expected_ann = hashes_by_path.get(ann_rel) or hashes_by_rec_kind.get((rid, "transcript_annotation"))
        v_ann = check_artifact_hash(ann_path, expected_ann, "transcript_annotation")

        sha256_verified = {
            "audio": v_audio,
            "meta": v_meta,
            "annotation": v_ann,
        }

        actual_audio_sha256 = compute_file_sha256(dst) if dst.exists() else ""

        # Duration
        try:
            dur = round(sf.info(str(dst)).duration, 3)
        except Exception as e:
            log.warning("Could not read duration for %s: %s", dst, e)
            dur = 0.0
            if csv_row.get("duration"):
                try:
                    dur = round(float(csv_row["duration"]), 3)
                except Exception:
                    pass

        csv_dur_raw = csv_row.get("duration")
        if csv_dur_raw:
            try:
                csv_dur = float(csv_dur_raw)
                if dur > 0 and abs(dur - csv_dur) > 0.5:
                    log.warning("Duration discrepancy for %s: soundfile=%.3f, csv=%.3f", dst.name, dur, csv_dur)
            except (ValueError, TypeError):
                pass

        # Text / Roman Hinglish check
        l1_transcript = (ann_obj.get("level1_transcript") or "").strip()
        review_status = (ann_obj.get("review_status") or csv_row.get("review_status") or "PENDING").strip().upper()
        has_devanagari = bool(re.search(r"[\u0900-\u097F]", l1_transcript))
        if has_devanagari and review_status != "PENDING":
            reference_text = l1_transcript
        else:
            reference_text = None

        prompt_roman = (
            l1_transcript
            or (meta_obj.get("prompt") if isinstance(meta_obj, dict) else "")
            or (csv_row.get("text") if isinstance(csv_row, dict) else "")
            or (up_man.get("sentences", [{}])[0].get("hi_text") if isinstance(up_man, dict) and up_man.get("sentences") else "")
            or ""
        ).strip()

        speaker_id = (
            csv_row.get("speaker_id")
            or spk_reg.get("speaker_id")
            or (meta_obj.get("speaker_id") if isinstance(meta_obj, dict) else None)
            or (up_man.get("speaker_id") if isinstance(up_man, dict) else None)
        )

        record_entry = {
            "record_id": rid,
            "rel_audio_path": rel,
            "corpus": corpus,
            "sha256_verified": sha256_verified,
            "csv": {str(k): sanitize_json_value(v) for k, v in csv_row.items()},
            "meta": sanitize_json_value(meta_obj),
            "annotation": sanitize_json_value(ann_obj),
            "upstream_manifest": sanitize_json_value(up_man),
            "source_registry": sanitize_json_value(src_reg),
            "processing_run": sanitize_json_value(proc_run),
            "speaker_registry": sanitize_json_value(spk_reg),
            "prompt_roman": prompt_roman,
        }
        records_by_id[rid] = record_entry
        records_by_rel[rel] = record_entry

        manifest_entry = {
            "clip": rel,
            "id": rid,
            "dataset": name,
            "style": "natural",
            "duration": dur,
            "slice_start": 0.0,
            "slice_end": dur,
            "start": 0.0,
            "end": dur,
            "synthetic": synthetic,
            "corpus": corpus,
            "speaker_id": speaker_id,
            "reference_text": reference_text,
            "prompt_roman": prompt_roman,
            "source_file": rel,
            "sha256": actual_audio_sha256,
        }
        entries.append(manifest_entry)

    # 5. Save voices_store_cache.json
    cache_data = {
        "upstream_dir": str(upstream_dir.as_posix()),
        "records": records_by_id,
        "by_rel": records_by_rel,
    }
    cache_path = out_dir / "voices_store_cache.json"
    cache_path.write_text(json.dumps(cache_data, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("%s: saved voices_store_cache (%d records) to %s", name, len(records_by_id), cache_path)

    # 6. Save/update manifest if manifest_path is provided
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        cur_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
        idx = {e.get("clip"): i for i, e in enumerate(cur_manifest)}
        for e in entries:
            if e.get("clip") in idx:
                cur_manifest[idx[e["clip"]]] = e
            else:
                idx[e["clip"]] = len(cur_manifest)
                cur_manifest.append(e)
        manifest_path.write_text(json.dumps(cur_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        log.info("%s: updated manifest at %s with %d entries", name, manifest_path, len(entries))

    return entries


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", action="append", help="name from hf_sources.json (repeatable); default all")
    ap.add_argument("--repo", help="one-off dataset repo id, not in the registry")
    ap.add_argument("--format", choices=["files", "parquet", "voices_store"], help="format for --repo (files, parquet, or voices_store)")
    ap.add_argument("--subset", action="append", help="optional subset filter for parquet sources (repeatable)")
    ap.add_argument("--synthetic", action="store_true", help="with --repo: mark clips as synthetic")
    ap.add_argument("--limit", type=int, help="max files per source (for trials)")
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--manifest", type=Path, default=None, help="custom dataset manifest path (default: data/dataset_manifest.json or args.out / 'dataset_manifest.json')")
    ap.add_argument("--token", help="Hugging Face read token override")
    args = ap.parse_args()

    sources = json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else []
    if args.repo:
        sources = [{
            "name": args.repo.split("/")[-1][:12],
            "repo_id": args.repo,
            "format": args.format or "files",
            "audio_prefix": "audio/" if args.format == "voices_store" else "",
            "synthetic": args.synthetic
        }]
    elif args.source:
        sources = [s for s in sources if s["name"] in args.source]
    if not sources:
        log.error("No sources selected (check hf_sources.json).")
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    if args.manifest is not None:
        manifest_path = args.manifest
    elif args.out != Path("data"):
        manifest_path = args.out / "dataset_manifest.json"
    else:
        manifest_path = Path("data/dataset_manifest.json")

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    index = {e["clip"]: i for i, e in enumerate(manifest)}
    for src in sources:
        try:
            fmt = src.get("format", "files")
            if fmt == "parquet":
                src_entries = fetch_parquet_source(src, args.out, args.limit, subset_filter=args.subset, token=args.token)
            elif fmt == "voices_store":
                src_entries = fetch_voices_store_source(
                    src,
                    args.out,
                    args.limit,
                    revision=src.get("revision"),
                    token=args.token,
                    manifest_path=manifest_path,
                )
            else:
                src_entries = fetch_source(src, args.out, args.limit, token=args.token)
            for e in src_entries:
                if e["clip"] in index:
                    manifest[index[e["clip"]]] = e      # refresh provenance
                else:
                    index[e["clip"]] = len(manifest)
                    manifest.append(e)
            manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception as exc:
            log.error("Failed to fetch source %s: %s", src.get("name"), exc)
            if len(sources) == 1:
                raise
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Manifest now lists %d clips: %s", len(manifest), manifest_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
