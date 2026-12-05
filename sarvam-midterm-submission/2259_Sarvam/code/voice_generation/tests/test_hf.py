"""Unit tests for Hugging Face Hub dataset preparation, ordering, and sync."""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
import pytest
import soundfile as sf

from meeseks.hf import prepare_hf_dataset, upload_to_hf_hub
from meeseks.schema import read_jsonl, validate_record, write_jsonl


def make_dummy_source(tmp_path: Path, count: int = 5) -> tuple[Path, Path]:
    src_dir = tmp_path / "source"
    audio_dir = src_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    bank_dir = tmp_path / "bank"
    bank_dir.mkdir(parents=True, exist_ok=True)

    sr = 24000
    # Create reference audio for voice_1
    ref_wav = bank_dir / "voice_1.wav"
    sf.write(str(ref_wav), np.zeros(int(sr * 2.0), dtype=np.float32), sr, subtype="PCM_16")

    num_words = ["एक", "दो", "तीन", "चार", "पांच", "छह", "सात", "आठ", "नौ", "दस", "ग्यारह", "बारह"]
    records = []
    for i in range(1, count + 1):
        w_num = num_words[(i - 1) % len(num_words)]
        rel_audio = f"audio/raw_{i}.wav"
        y = np.zeros(int(sr * 1.5), dtype=np.float32)
        sf.write(str(src_dir / rel_audio), y, sr, subtype="PCM_16")

        records.append({
            "id": f"raw_{i}",
            "audio": rel_audio,
            "duration": 1.5,
            "speaker_id": f"spk_{i % 2}",
            "source": {
                "corpus": "test_corpus",
                "source_file": rel_audio,
                "start": 0.0,
                "end": 1.5,
                "synthetic": True,
                "model": "test_model",
                "voice": "voice_1",
            },
            "sentences": [
                {
                    "hi_text": f"यह वाक्य संख्या {w_num} है।",
                    "hi_start": 0.05,
                    "hi_end": 1.45,
                    "en_text": f"This is sentence number {i}.",
                    "en_alt": [],
                }
            ],
            "hi_words": [],
            "translation_method": "human_translated_and_reviewed",
            "pipeline": {
                "sentence_id": f"seed_{i:04d}",
                "voice_id": "voice_1",
                "category": "banking",
                "cer": 0.02,
                "wer": 0.04,
                "speaking_rate_ratio": 1.05,
                "speaker_similarity": 0.92,
                "attempt": 1,
                "gen_sec": 0.45,
                "seed": 42 + i,
                "status": "PASS",
            },
        })

    write_jsonl(src_dir / "manifest.jsonl", records)
    return src_dir, bank_dir


def test_prepare_hf_dataset_sequential_order(tmp_path: Path):
    src, bank = make_dummy_source(tmp_path, count=12)
    hf_dir = tmp_path / "voice_cloning_dataset"

    stats = prepare_hf_dataset(
        source_dir=src,
        out_dir=hf_dir,
        prefix="rec-vc-",
        digits=6,
        refs_dir=bank,
    )
    assert stats["records"] == 12
    assert stats["first_id"] == "rec-vc-000001"
    assert stats["last_id"] == "rec-vc-000012"
    assert stats["total_hours"] == round((12 * 1.5) / 3600.0, 4)

    # 1. Check audio path layout (audio/synthetic/rec-vc-000001.wav)
    assert (hf_dir / "audio" / "synthetic" / "rec-vc-000001.wav").exists()
    assert (hf_dir / "audio" / "synthetic" / "rec-vc-000012.wav").exists()

    # 2. Check metadata.csv columns and metrics
    assert (hf_dir / "metadata.csv").exists()
    with open(hf_dir / "metadata.csv", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
        assert len(reader) == 12
        row0 = reader[0]
        # Exact column layout
        assert row0["audio"] == "audio/synthetic/rec-vc-000001.wav"
        assert row0["file_name"] == "audio/synthetic/rec-vc-000001.wav"
        assert row0["id"] == "rec-vc-000001"
        assert row0["seedid"] == "seed_0001"
        assert row0["reference_id"] == "voice_1"
        assert row0["text"] == "यह वाक्य संख्या एक है।"
        assert row0["en_text"] == "This is sentence number 1."
        assert row0["speaker_id"] == "spk_1"
        assert float(row0["duration"]) == 1.5
        # Metrics from voice cloning
        assert float(row0["cer"]) == 0.02
        assert float(row0["wer"]) == 0.04
        assert float(row0["speaking_rate_ratio"]) == 1.05
        assert float(row0["speaker_similarity"]) == 0.92
        assert row0["attempts"] == "1"
        assert row0["first_try"] == "true"
        assert row0["status"] == "PASS"
        assert float(row0["gen_sec"]) == 0.45
        assert float(row0["rtf"]) == 0.3  # 0.45 / 1.5 = 0.3
        assert row0["seed"] == "43"
        assert row0["category"] == "banking"
        assert row0["sample_rate"] == "24000"
        assert row0["channels"] == "1"
        assert row0["bit_depth"] == "16"
        assert row0["clipping_ratio"] == "0.000000"

    # 3. Check seed_texts/seed_texts.csv (STRICTLY seedid and text only)
    assert (hf_dir / "seed_texts" / "seed_texts.csv").exists()
    with open(hf_dir / "seed_texts" / "seed_texts.csv", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        assert header == ["seedid", "text"]
        rows = list(reader)
        assert len(rows) == 12
        assert rows[0] == ["seed_0001", "यह वाक्य संख्या एक है।"]

    # 4. Check reference audio preservation
    assert (hf_dir / "reference_audio" / "synthetic_voice_refs" / "voice_1.wav").exists()

    # 5. Check clean Section 5.2 manifest.jsonl (No pipeline or extra root keys)
    manifest_recs = read_jsonl(hf_dir / "manifest.jsonl")
    assert len(manifest_recs) == 12
    rec0 = manifest_recs[0]
    assert rec0["id"] == "rec-vc-000001"
    assert rec0["audio"] == "audio/synthetic/rec-vc-000001.wav"
    assert "pipeline" not in rec0  # Strict compliance with Section 4.3 of spec
    # Validate against Problem Statement Section 5.2 schema
    issues = validate_record(rec0, audio_root=hf_dir, stage="synth", sample_rate=24000)
    assert issues == []

    # 6. Check provenance registries
    assert (hf_dir / "provenance" / "corpus_registry.jsonl").exists()
    assert (hf_dir / "provenance" / "source_registry.jsonl").exists()
    assert (hf_dir / "provenance" / "speaker_registry.jsonl").exists()
    assert (hf_dir / "provenance" / "generation_registry.jsonl").exists()
    assert (hf_dir / "provenance" / "artifact_hashes.csv").exists()

    gen_recs = read_jsonl(hf_dir / "provenance" / "generation_registry.jsonl")
    assert len(gen_recs) == 12
    assert gen_recs[0]["record_id"] == "rec-vc-000001"
    assert gen_recs[0]["seed_text_id"] == "seed_0001"
    assert gen_recs[0]["reference_audio_id"] == "voice_1"
    assert gen_recs[0]["cer"] == 0.02
    assert gen_recs[0]["wer"] == 0.04

    # 7. Check README.md frontmatter
    readme = (hf_dir / "README.md").read_text(encoding="utf-8")
    assert "metadata.csv" in readme
    assert "dtype: audio" in readme
    assert "language:\n- hi" in readme
    assert "rec-vc-000001.wav" in readme


def test_upload_to_hf_hub_checks_permissions(tmp_path: Path, monkeypatch):
    hf_dir = tmp_path / "staged"
    hf_dir.mkdir()

    # Missing metadata.csv raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        upload_to_hf_hub(hf_dir, repo_id="organization/test-dataset")

    # Staged with metadata.csv and audio/
    (hf_dir / "metadata.csv").write_text("file_name,transcription\n", encoding="utf-8")
    (hf_dir / "audio").mkdir()

    # Mock HfApi returning read-only token
    class MockHfApi:
        def __init__(self, token=None):
            pass

        def whoami(self):
            return {
                "name": "organization",
                "auth": {"accessToken": {"displayName": "Test-Token", "role": "read"}},
            }

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "HfApi", MockHfApi)

    with pytest.raises(PermissionError) as exc_info:
        upload_to_hf_hub(hf_dir, repo_id="organization/test-dataset")
    assert "read" in str(exc_info.value)
    assert "write" in str(exc_info.value)
