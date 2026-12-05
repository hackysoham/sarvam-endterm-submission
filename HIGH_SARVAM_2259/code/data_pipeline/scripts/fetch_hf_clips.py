"""Fetch diverse Hindi speech evaluation clips from Hugging Face repositories."""
from __future__ import annotations

import io
import json
import logging
import random
from pathlib import Path

import soundfile as sf
from datasets import Audio, load_dataset
from huggingface_hub import HfApi, get_token

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("fetch_clips")

PROVENANCE_PATH = Path("provenance/sources.json")
ID_KEYS = ("id", "utterance_id", "utt_id", "audio_id", "file_id", "filename", "file_name", "audio_filepath", "path")
SPEAKER_KEYS = ("speaker_id", "speaker", "spk_id", "client_id")
TEXT_KEYS = ("text", "transcript", "transcription", "sentence", "verbatim", "normalized")


def row_identity(sample: dict, audio_obj: dict) -> tuple[str | None, str | None, str | None]:
    """Return (row id, speaker id, reference transcript) for a dataset row, where available."""
    row_id = next((str(sample[k]) for k in ID_KEYS if sample.get(k) not in (None, "")), None)
    if row_id is None and audio_obj.get("path"):
        row_id = str(audio_obj["path"])
    speaker = next((str(sample[k]) for k in SPEAKER_KEYS if sample.get(k) not in (None, "")), None)
    text = next((str(sample[k]) for k in TEXT_KEYS if isinstance(sample.get(k), str) and sample[k].strip()), None)
    return row_id, speaker, text

# Gram Vaani (OpenSLR 118): licence allows academic use; redistribution is not
# addressed. Keep written permission on file and declare it in data_card.md.
TARGETS = [
    {
        "name": "indicvoices",
        "dataset_id": "ai4bharat/IndicVoices",
        "config": "hindi",
        "split": "train",
        "needed": 40,
        "style": "extempore",
    },
    {
        "name": "gramvaani",
        "dataset_id": "Trelis/vistaar-hi-gramvaani-test",
        "config": None,
        "split": "test",
        "needed": 20,
        "style": "extempore",
    },
    {
        "name": "shrutilipi",
        "dataset_id": "ai4bharat/Shrutilipi",
        "config": "hindi",
        "split": "train",
        "needed": 20,
        "style": "extempore",
    },
    {
        "name": "rasa",
        "dataset_id": "ai4bharat/Rasa",
        "config": "Hindi",
        "split": "train",
        "needed": 20,
        "style": "read",
    },
]


def slice_audio_bytes(
    audio_bytes: bytes,
    min_dur: float = 10.0,
    max_dur: float = 30.0,
) -> tuple[object, int, float, float, float] | None:
    """Decode and extract a 10-30s audio segment from raw audio bytes.

    If 10.0 <= duration <= 30.0, the whole clip is preserved.
    If duration > 30.0, a random 10-30s window is sliced.
    If duration < 10.0, returns None to skip.
    """
    try:
        data, sr = sf.read(io.BytesIO(audio_bytes))
    except Exception as e:
        log.debug("Audio decode error: %s", e)
        return None

    duration = len(data) / sr
    if duration < min_dur:
        return None

    if duration <= max_dur:
        # Keep the entire clip intact
        return data, sr, 0.0, round(duration, 2), round(duration, 2)

    # Audio is longer than max_dur; randomly slice between min_dur and max_dur
    clip_len = random.uniform(min_dur, max_dur)
    max_start = duration - clip_len
    start_sec = random.uniform(0.0, max_start)
    end_sec = start_sec + clip_len

    start_frame = int(start_sec * sr)
    stop_frame = int(end_sec * sr)
    sliced = data[start_frame:stop_frame]

    return sliced, sr, round(start_sec, 2), round(end_sec, 2), round(clip_len, 2)


def fetch_dataset_clips(
    target: dict,
    output_dir: Path,
    min_dur: float = 10.0,
    max_dur: float = 30.0,
) -> tuple[list[dict], dict[str, dict]]:
    """Save clips from one dataset; return (manifest entries, provenance by clip stem)."""
    name = target["name"]
    needed = target["needed"]
    style = target["style"]
    dataset_id = target["dataset_id"]
    config = target.get("config")
    split = target.get("split", "train")

    log.info("Loading %s (%s, target: %d clips from %s)...", name, style, needed, dataset_id)

    # Pin the dataset commit so a rerun streams exactly the same rows.
    revision = target.get("revision") or HfApi().dataset_info(dataset_id).sha
    log.info("Pinned %s at revision %s", dataset_id, revision)
    kwargs = {"split": split, "streaming": True, "revision": revision}
    if config:
        ds = load_dataset(dataset_id, config, **kwargs)
    else:
        ds = load_dataset(dataset_id, **kwargs)

    audio_col_name = None
    for col, feat in ds.features.items():
        if isinstance(feat, Audio):
            ds = ds.cast_column(col, Audio(decode=False))
            audio_col_name = col

    # Random shuffle buffer for randomized selection
    try:
        ds = ds.shuffle(seed=42, buffer_size=100)
    except Exception as e:
        log.warning("Buffer shuffle not supported for %s: %s", name, e)

    results = []
    provenance: dict[str, dict] = {}
    clip_num = 1
    scanned = 0

    for sample in iter(ds):
        if len(results) >= needed:
            break

        scanned += 1
        audio_obj = None
        if audio_col_name and audio_col_name in sample:
            audio_obj = sample[audio_col_name]
        elif "audio" in sample:
            audio_obj = sample["audio"]
        elif "audio_filepath" in sample:
            audio_obj = sample["audio_filepath"]

        if not audio_obj:
            continue

        raw_bytes = audio_obj.get("bytes")
        if not raw_bytes:
            continue

        sliced_result = slice_audio_bytes(raw_bytes, min_dur, max_dur)
        if sliced_result is None:
            continue

        data, sr, start_s, end_s, dur_s = sliced_result
        row_id, speaker, ref_text = row_identity(sample, audio_obj)
        if row_id is None:
            # Without a row id, source.source_file would be empty, which fails the gate.
            log.warning("Skipping a %s row with no id or audio path", name)
            continue
        dst_filename = f"{name}_{clip_num:03d}.wav"
        dst_path = output_dir / dst_filename

        sf.write(str(dst_path), data, sr)

        results.append({
            "clip": dst_filename,
            "dataset": name,
            "style": style,
            "duration": dur_s,
            "slice_start": start_s,
            "slice_end": end_s,
        })
        provenance[Path(dst_filename).stem] = {
            "corpus": name,
            "source_file": f"hf://datasets/{dataset_id}@{revision}/{config or 'default'}/{split}/{row_id}",
            "start": start_s,
            "end": end_s,
            "synthetic": False,
            "speaker_id": f"{name}:{speaker}" if speaker else None,
            "reference_text": ref_text,
        }
        log.info("[%d/%d] Saved %s (%.2fs, scanned %d)", len(results), needed, dst_filename, dur_s, scanned)
        clip_num += 1

    return results, provenance


def main() -> None:
    token = get_token()
    if not token:
        log.warning(
            "No Hugging Face token found. Gated datasets will fail without authentication.",
        )

    output_dir = Path("data")
    output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(42)
    manifest = []
    provenance: dict[str, dict] = {}

    for target in TARGETS:
        entries, prov = fetch_dataset_clips(target, output_dir)
        manifest.extend(entries)
        provenance.update(prov)

    PROVENANCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROVENANCE_PATH.write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8",
    )
    log.info("Wrote source provenance for %d clips to %s", len(provenance), PROVENANCE_PATH)

    manifest_path = output_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    log.info(
        "Finished! Extracted %d total clips into %s. Manifest: %s",
        len(manifest), output_dir, manifest_path,
    )


if __name__ == "__main__":
    main()
