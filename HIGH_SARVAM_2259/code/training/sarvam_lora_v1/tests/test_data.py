import json
from pathlib import Path

import numpy as np
import soundfile as sf
import pytest
import torch

from sarvam_lora_sft.config import ConfigError
from sarvam_lora_sft.data import (
    field_paths_from_config,
    load_mono_float32_wav,
    manifest_summary,
    validate_training_manifest,
)


FIELD_MAP = {
    "pair_id": "pair.id",
    "part_a_record_id": "pair.part_a_id",
    "source_revision": None,
    "source_audio": "audio.source",
    "target_audio": "audio.target",
    "target_text": "target.text",
    "target_words": "target.words",
    "span_start": "start",
    "span_end": "end",
    "span_text": "word",
    "bulbul_model": "bulbul.model",
    "bulbul_voice": "bulbul.voice",
    "bulbul_language_code": "bulbul.language_code",
    "bulbul_sample_rate": "bulbul.sample_rate",
    "bulbul_pace": "bulbul.pace",
    "bulbul_temperature": "bulbul.temperature",
}


def _record(source_path: str, target_path: str):
    return {
        "pair": {"id": "pair-1", "part_a_id": "part-a-1"},
        "audio": {"source": source_path, "target": target_path},
        "target": {
            "text": "hello world",
            "words": [
                {"word": "hello", "start": 0.3, "end": 0.7},
                {"word": "world", "start": 0.8, "end": 1.2},
            ],
        },
        "bulbul": {
            "model": "bulbul:v3",
            "voice": "shubh",
            "language_code": "en-IN",
            "sample_rate": 24000,
            "pace": 1.0,
            "temperature": 0.6,
        },
    }


def _write_wav(path: Path, values, sr=24_000):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.asarray(values, dtype=np.float32), sr, subtype="PCM_16")


def _config(source: Path, target: Path, part_a: Path, train: Path):
    return {
        "data": {
            "field_map": FIELD_MAP,
            "audio_roots": {"source": str(source), "target": str(target)},
            "part_a_manifest": str(part_a),
            "part_a_revision": "rev-test",
            "training_manifest": str(train),
        }
    }


def test_field_map_requires_actual_pair_schema_instead_of_guessing():
    with pytest.raises(ConfigError, match="Complete data.field_map"):
        field_paths_from_config({"field_map": {"pair_id": "id"}})


def test_validate_training_manifest_checks_part_a_lineage_and_wavs(tmp_path):
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    _write_wav(source_root / "source.wav", np.full(24_000, 0.1, dtype=np.float32))
    target_samples = np.zeros(48_000, dtype=np.float32)
    target_samples[12_000:] = 0.2
    _write_wav(target_root / "target.wav", target_samples)

    part_a = tmp_path / "part_a.jsonl"
    part_a.write_text(
        json.dumps({"id": "part-a-1", "audio": "source.wav"}) + "\n",
        encoding="utf-8",
    )
    train = tmp_path / "pairs.jsonl"
    train.write_text(
        json.dumps(_record("source.wav", "target.wav")) + "\n", encoding="utf-8"
    )

    config = _config(source_root, target_root, part_a, train)
    report, index = validate_training_manifest(config)

    assert report.valid_count == 1
    assert report.error_count == 0
    assert index == {"part-a-1": "rev-test"}
    summary = manifest_summary(report)
    assert summary["source_duration_seconds"]["mean"] == pytest.approx(1.0)
    assert summary["target_duration_seconds"]["mean"] == pytest.approx(2.0)


def test_audio_loading_preserves_complete_silence_inclusive_waveform(tmp_path):
    path = tmp_path / "target.wav"
    values = np.zeros(24_000, dtype=np.float32)
    values[6_000:] = 0.25
    _write_wav(path, values)

    waveform = load_mono_float32_wav(path)

    assert waveform.shape == (1, 1, 24_000)
    assert waveform.dtype == torch.float32
    assert torch.all(waveform[0, 0, :6_000] == 0)
    assert torch.allclose(
        waveform[0, 0, 6_000:],
        torch.full_like(waveform[0, 0, 6_000:], 0.25),
        atol=1e-4,
    )


def test_part_a_index_duplicate_ids_fail_closed(tmp_path):
    from sarvam_lora_sft.data import load_part_a_revision_index

    part_a = tmp_path / "part_a.jsonl"
    part_a.write_text(
        json.dumps({"id": "same", "audio": "one.wav"})
        + "\n"
        + json.dumps({"id": "same", "audio": "two.wav"})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="Duplicate Part-A record id"):
        load_part_a_revision_index(part_a, "rev-test")


def test_pair_cannot_cite_approved_id_with_different_source_audio(tmp_path):
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    _write_wav(source_root / "approved.wav", np.zeros(24_000, dtype=np.float32))
    _write_wav(source_root / "substituted.wav", np.full(24_000, 0.2, dtype=np.float32))
    _write_wav(target_root / "target.wav", np.full(24_000, 0.1, dtype=np.float32))

    part_a = tmp_path / "part_a.jsonl"
    part_a.write_text(
        json.dumps({"id": "part-a-1", "audio": "approved.wav"}) + "\n",
        encoding="utf-8",
    )
    train = tmp_path / "pairs.jsonl"
    train.write_text(
        json.dumps(_record("substituted.wav", "target.wav")) + "\n",
        encoding="utf-8",
    )

    report, _ = validate_training_manifest(
        _config(source_root, target_root, part_a, train)
    )

    assert report.error_count == 1
    assert any(
        "source audio bytes do not match Part-A" in error
        for error in report.entries[0].errors
    )
