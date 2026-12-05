"""Modular English Audio Generation via Sarvam TTS API.

Generates English target audio (bulbul:v3, shubh voice, en-IN, 24 kHz) 
with temperature=0.7 and pace=1.0 as per team spec.

Uses SarvamAI SDK for TTS conversion and Hugging Face Hub for deduplication.
"""

from __future__ import annotations

import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import EntryNotFoundError
from sarvamai import SarvamAI
from sarvamai.play import save
from tqdm.auto import tqdm

# ─── Configuration (Problem Statement Constraints) ─────────────────────────
TTS_MODEL = "bulbul:v3"
TTS_SPEAKER = "shubh"
TTS_LANGUAGE = "en-IN"
TTS_SAMPLE_RATE = 24_000
TTS_PACE = 1.0
TTS_TEMPERATURE = 0.7

HF_REPO_ID = "team2-2-59/sarvam-midterm-dataset"
REMOTE_META_PATH = "english_target_audio/metadata.jsonl"

DEFAULT_OUTPUT_DIR = "generated_audio"
DEFAULT_MAX_WORKERS = 10
DEFAULT_CHUNK_PARTS = 20


def _require_env() -> tuple[str, str]:
    """Lazy-load and validate required environment variables."""
    load_dotenv()
    sarvam_key = os.getenv("SARVAM_API_KEY")
    hf_tok = os.getenv("HF_TOKEN")
    if not sarvam_key:
        raise RuntimeError("SARVAM_API_KEY not set. See .env.example")
    if not hf_tok:
        raise RuntimeError("HF_TOKEN not set. See .env.example")
    return sarvam_key, hf_tok


@dataclass
class TTSResult:
    """Result of a single TTS generation attempt."""
    success: bool
    record_id: str
    message: str
    metadata: Optional[dict[str, Any]] = None


class SarvamTTSClient:
    """Thin wrapper around SarvamAI client for deterministic TTS calls."""

    def __init__(self, api_key: str):
        self.client = SarvamAI(api_subscription_key=api_key)

    def generate(self, text: str, output_path: Path) -> bytes:
        """Generate speech and save as WAV via SDK."""
        audio = self.client.text_to_speech.convert(
            text=text,
            language_code=TTS_LANGUAGE,
            model=TTS_MODEL,
            speaker=TTS_SPEAKER,
            speech_sample_rate=TTS_SAMPLE_RATE,
            pace=TTS_PACE,
            temperature=TTS_TEMPERATURE,
        )
        save(audio, str(output_path))
        return audio


def load_manifest(manifest_path: str | Path) -> list[dict[str, Any]]:
    """Load JSONL manifest, skipping corrupted lines."""
    dataset = []
    corrupted = 0
    path = Path(manifest_path)
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line_num, line in enumerate(f, 1):
            if line.strip():
                try:
                    dataset.append(json.loads(line))
                except json.JSONDecodeError as e:
                    corrupted += 1
                    if corrupted <= 5:
                        print(f"Warning: Skipping invalid JSON on line {line_num}: {e}")
    if corrupted:
        print(f"Total corrupted/skipped lines: {corrupted}")
    return dataset


def chunk_dataset(dataset: list[dict], num_parts: int = DEFAULT_CHUNK_PARTS) -> list[list[dict]]:
    """Split dataset into N roughly equal chunks."""
    total = len(dataset)
    if total == 0:
        raise ValueError("Dataset is empty")
    chunk_size = math.ceil(total / num_parts)
    return [dataset[i:i + chunk_size] for i in range(0, total, chunk_size)]


def fetch_processed_ids(hf_token: str) -> set[str]:
    """Fetch already-processed record IDs from Hugging Face metadata."""
    processed = set()
    print("Checking Hugging Face for already processed files...")
    try:
        downloaded = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=REMOTE_META_PATH,
            repo_type="dataset",
            token=hf_token,
        )
        with open(downloaded, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("id"):
                        processed.add(rec["id"])
        print(f"Found {len(processed)} records already on Hugging Face.")
    except EntryNotFoundError:
        print("No existing metadata on Hugging Face. Starting fresh.")
    except Exception as e:
        print(f"Note: Could not fetch remote metadata: {e}")
    return processed


def load_local_processed_ids(local_meta_path: Path, existing: set[str]) -> set[str]:
    """Merge local metadata IDs into the processed set."""
    if not local_meta_path.exists():
        return existing
    with local_meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if rec.get("id"):
                    existing.add(rec["id"])
    return existing


def process_record(
    record: dict[str, Any],
    tts_client: SarvamTTSClient,
    output_dir: Path,
    processed_ids: set[str],
) -> TTSResult:
    """Process a single record: skip if done, otherwise generate TTS."""
    record_id = record.get("id", "unknown_id")

    if record_id in processed_ids:
        return TTSResult(True, record_id, "Already processed (in cache)")

    sentences = record.get("sentences", [])
    if not sentences:
        return TTSResult(False, record_id, "No sentences found")

    en_text = sentences[0].get("en_text", "")
    hi_text = sentences[0].get("hi_text", "")

    if not en_text:
        return TTSResult(False, record_id, "No English text found")

    file_name = f"{record_id}.wav"
    file_path = output_dir / file_name

    metadata = {
        "file_name": file_name,
        "id": record_id,
        "en_text": en_text,
        "hi_text": hi_text,
    }

    if file_path.exists():
        return TTSResult(True, record_id, "Already exists locally", metadata)

    try:
        tts_client.generate(en_text, file_path)
        return TTSResult(True, record_id, "Success", metadata)
    except Exception as e:
        return TTSResult(False, record_id, str(e), None)


def generate_audio_batch(
    manifest_path: str | Path,
    part_index: int,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    max_workers: int = DEFAULT_MAX_WORKERS,
    num_parts: int = DEFAULT_CHUNK_PARTS,
    hf_token: str | None = None,
    sarvam_api_key: str | None = None,
) -> dict[str, int]:
    """Generate audio for one chunk of the manifest."""
    if hf_token is None or sarvam_api_key is None:
        sarvam_api_key, hf_token = _require_env()

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    local_meta_path = output / "metadata.jsonl"

    # 1. Load and chunk
    dataset = load_manifest(manifest_path)
    chunks = chunk_dataset(dataset, num_parts)

    if not (0 <= part_index < len(chunks)):
        raise IndexError(f"part_index must be in 0..{len(chunks)-1}")

    active_chunk = chunks[part_index]
    print(f"Selected Part {part_index + 1} containing {len(active_chunk)} records")

    # 2. Dedupe against HF + local
    processed_ids = fetch_processed_ids(hf_token)
    processed_ids = load_local_processed_ids(local_meta_path, processed_ids)

    # 3. Generate
    tts_client = SarvamTTSClient(sarvam_api_key)
    results = {"success": 0, "skipped": 0, "failed": 0}
    batch_metadata = []

    print(f"Starting concurrent TTS for {len(active_chunk)} records with {max_workers} workers...")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_record, rec, tts_client, output, processed_ids): rec
            for rec in active_chunk
        }

        for fut in tqdm(as_completed(futures), total=len(active_chunk), desc="Generating Audio"):
            result = fut.result()
            if result.success:
                if "Already" in result.message:
                    results["skipped"] += 1
                else:
                    results["success"] += 1
                if result.metadata:
                    batch_metadata.append(result.metadata)
            else:
                results["failed"] += 1

    # 4. Append new metadata locally
    if batch_metadata:
        with local_meta_path.open("a", encoding="utf-8") as f:
            for meta in batch_metadata:
                f.write(json.dumps(meta, ensure_ascii=False) + "\n")
        print(f"Appended {len(batch_metadata)} new metadata records locally.")

    return results


def upload_to_huggingface(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    hf_repo_id: str = HF_REPO_ID,
    hf_token: str | None = None,
) -> None:
    """Upload generated audio folder to Hugging Face dataset."""
    if hf_token is None:
        _, hf_token = _require_env()

    output = Path(output_dir)
    local_meta_path = output / "metadata.jsonl"

    if hf_repo_id == "YOUR_USERNAME/YOUR_DATASET_NAME":
        print("Warning: Update HF_REPO_ID before uploading.")
        return

    api = HfApi()
    remote_meta = REMOTE_META_PATH

    # 1. Fetch existing remote metadata
    existing_ids = set()
    remote_records = []
    print("Checking remote repository for existing metadata...")
    try:
        downloaded = hf_hub_download(
            repo_id=hf_repo_id,
            filename=remote_meta,
            repo_type="dataset",
            token=hf_token,
        )
        with open(downloaded, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    existing_ids.add(rec.get("id"))
                    remote_records.append(rec)
        print(f"Found {len(existing_ids)} records on Hugging Face.")
    except EntryNotFoundError:
        print("No existing metadata on Hugging Face. Starting fresh.")

    # 2. Read local, keep only new
    new_records = []
    if local_meta_path.exists():
        with local_meta_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("id") not in existing_ids:
                        new_records.append(rec)
                        existing_ids.add(rec["id"])

    # 3. Merge and rewrite local metadata (full dataset)
    if remote_records or new_records:
        all_records = remote_records + new_records
        with local_meta_path.open("w", encoding="utf-8") as f:
            for rec in all_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Merged {len(new_records)} new records. Total: {len(all_records)}")

    # 4. Upload folder
    print(f"\nUploading to {hf_repo_id}...")
    try:
        api.upload_folder(
            folder_path=str(output),
            repo_id=hf_repo_id,
            repo_type="dataset",
            path_in_repo="english_target_audio",
            token=hf_token,
        )
        print("Upload complete!")
    except Exception as e:
        print(f"Upload error: {e}")
        raise


def main(
    manifest_path: str,
    part: int,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    max_workers: int = DEFAULT_MAX_WORKERS,
    num_parts: int = DEFAULT_CHUNK_PARTS,
    upload: bool = False,
) -> None:
    """CLI entry point for batch TTS generation.

    Args:
        manifest_path: Path to input JSONL manifest.
        part: 1-indexed part number to process.
        output_dir: Local directory for generated WAVs + metadata.
        max_workers: Thread pool size.
        num_parts: Total chunks to divide manifest into.
        upload: Whether to upload to Hugging Face after generation.
    """
    print(f"Environment initialized. Audio -> ./{output_dir}/")
    results = generate_audio_batch(
        manifest_path=manifest_path,
        part_index=part - 1,
        output_dir=output_dir,
        max_workers=max_workers,
        num_parts=num_parts,
    )
    print(f"\nBatch complete:")
    print(f"  Generated: {results['success']}")
    print(f"  Skipped:   {results['skipped']}")
    print(f"  Failed:    {results['failed']}")

    if upload:
        upload_to_huggingface(output_dir=output_dir)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Sarvam TTS English Audio Generation")
    parser.add_argument("--manifest", required=True, help="Input manifest.jsonl")
    parser.add_argument("--part", type=int, required=True, help="Part number (1-indexed)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_DIR, help="Output directory")
    parser.add_argument("--workers", type=int, default=DEFAULT_MAX_WORKERS, help="Max workers")
    parser.add_argument("--num-parts", type=int, default=DEFAULT_CHUNK_PARTS, help="Total parts")
    parser.add_argument("--upload", action="store_true", help="Upload to Hugging Face after")
    args = parser.parse_args()

    main(
        manifest_path=args.manifest,
        part=args.part,
        output_dir=args.output,
        max_workers=args.workers,
        num_parts=args.num_parts,
        upload=args.upload,
    )