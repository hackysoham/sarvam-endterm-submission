import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from sarvam_lora_sft.audio_validation import AudioValidationConfig, inspect_audio
from sarvam_lora_sft.manifest import (
    FieldPaths,
    ManifestValidationError,
    PathRoots,
    iter_pairs,
    validate_manifest,
)


FIELDS = {
    "pair_id": "identity.key",
    "part_a_record_id": "source_reference.record",
    "source_revision": "source_reference.commit",
    "source_audio": "waveforms.original",
    "target_audio": "waveforms.synthesized",
    "target_text": "translation.english",
    "target_words": "alignment.tokens",
    "bulbul_model": "synthesis.engine_details.model",
    "bulbul_voice": "synthesis.engine_details.voice",
    "bulbul_language_code": "synthesis.engine_details.language",
    "bulbul_sample_rate": "synthesis.engine_details.sample_rate",
    "bulbul_pace": "synthesis.engine_details.pace",
    "bulbul_temperature": "synthesis.engine_details.temperature",
    "span_start": "timing.begin",
    "span_end": "timing.finish",
    "span_text": "token",
}


def make_row(source="src.wav", target="tgt.wav"):
    return {
        "identity": {"key": "pair-17"},
        "source_reference": {"record": "part-a-row-9", "commit": "rev-abc"},
        "waveforms": {"original": source, "synthesized": target},
        "translation": {"english": "hello world"},
        "synthesis": {
            "engine_details": {
                "model": "bulbul:v3",
                "voice": "shubh",
                "language": "en-IN",
                "sample_rate": 24_000,
                "pace": 1.0,
                "temperature": 0.2,
            }
        },
        "alignment": {
            "tokens": [
                {"timing": {"begin": 0.3, "finish": 0.7}, "token": "hello"},
                {"timing": {"begin": 0.8, "finish": 1.1}, "token": "world"},
            ]
        },
    }


def write_wav(path: Path, samples: np.ndarray, sample_rate=24_000):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, samples, sample_rate, subtype="PCM_16")


def write_manifest(path: Path, row):
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")


def test_configurable_paths_resolve_roots_and_allow_long_target_with_leading_silence(tmp_path):
    manifest_dir = tmp_path / "manifests"
    source_root = tmp_path / "source-files"
    target_root = tmp_path / "target-files"
    manifest_dir.mkdir()
    source = np.full(24_000, 0.12, dtype=np.float32)
    target = np.zeros(48_000, dtype=np.float32)
    target[12_000:] = 0.2
    write_wav(source_root / "src.wav", source)
    write_wav(target_root / "tgt.wav", target)
    manifest = manifest_dir / "pairs.jsonl"
    write_manifest(manifest, make_row())

    report = validate_manifest(
        manifest,
        FIELDS,
        PathRoots(source_root="../source-files", target_root="../target-files"),
    )

    assert report.rows_seen == 1
    assert report.valid_count == 1
    entry = report.entries[0]
    assert entry.source_audio.duration_seconds == pytest.approx(1.0)
    assert entry.target_audio.duration_seconds == pytest.approx(2.0)
    assert entry.record.target_text == "hello world"
    assert entry.record.target_words[0].start == 0.3
    assert entry.record.target_words[0].text == "hello"
    # Leading silence is valid and does not cause trimming or alignment shifts.
    assert entry.target_audio.frames == 48_000
    assert entry.record.source_audio == (source_root / "src.wav").resolve()
    assert entry.record.target_audio == (target_root / "tgt.wav").resolve()


def test_iterator_returns_typed_record_and_checks_part_a_link_fields(tmp_path):
    manifest = tmp_path / "pairs.jsonl"
    write_manifest(manifest, make_row())

    record = next(iter_pairs(manifest, FieldPaths.from_mapping(FIELDS)))

    assert record.pair_id == "pair-17"
    assert record.part_a_record_id == "part-a-row-9"
    assert record.source_revision == "rev-abc"
    assert record.target_text == "hello world"
    assert record.bulbul_voice == "shubh"
    assert record.bulbul_language_code == "en-IN"

    bad = make_row()
    bad["source_reference"]["commit"] = ""
    write_manifest(manifest, bad)
    with pytest.raises(ManifestValidationError, match="line 1.*source_revision"):
        list(iter_pairs(manifest, FIELDS))


def test_optional_offline_part_a_index_checks_id_and_revision_pair(tmp_path):
    manifest = tmp_path / "pairs.jsonl"
    write_manifest(manifest, make_row())

    valid = validate_manifest(
        manifest,
        FIELDS,
        check_audio=False,
        known_part_a_revisions={"part-a-row-9": "rev-abc"},
    )
    stale = validate_manifest(
        manifest,
        FIELDS,
        check_audio=False,
        known_part_a_revisions={"part-a-row-9": "rev-old"},
    )
    unknown = validate_manifest(
        manifest,
        FIELDS,
        check_audio=False,
        known_part_a_revisions={},
    )

    assert valid.valid_count == 1
    assert "does not match revision" in stale.entries[0].errors[0]
    assert "not present" in unknown.entries[0].errors[0]


def test_row_revision_path_and_span_text_path_can_be_absent_or_null(tmp_path):
    manifest = tmp_path / "pairs.jsonl"
    row = make_row()
    del row["source_reference"]["commit"]
    row["alignment"]["tokens"][0]["token"] = None
    write_manifest(manifest, row)
    paths_without_optional_fields = {
        key: value for key, value in FIELDS.items()
        if key not in {"source_revision", "span_text"}
    }
    record = next(iter_pairs(manifest, paths_without_optional_fields))
    paths_with_null_optional_fields = dict(
        FIELDS, source_revision=None, span_text=None
    )
    null_path_record = next(iter_pairs(manifest, paths_with_null_optional_fields))
    configured_optional_paths_record = next(iter_pairs(manifest, FIELDS))

    assert record.source_revision is None
    assert record.target_words[0].text is None
    assert null_path_record.source_revision is None
    assert null_path_record.target_words[0].text is None
    assert configured_optional_paths_record.source_revision is None
    assert configured_optional_paths_record.target_words[0].text is None


def test_default_part_a_revision_is_used_only_for_offline_reference_check(tmp_path):
    manifest = tmp_path / "pairs.jsonl"
    write_manifest(manifest, make_row())
    paths_without_row_revision = {
        key: value for key, value in FIELDS.items() if key != "source_revision"
    }
    reference_index = {"part-a-row-9": "dataset-revision-xyz"}

    no_default = validate_manifest(
        manifest,
        paths_without_row_revision,
        check_audio=False,
        known_part_a_revisions=reference_index,
    )
    correct_default = validate_manifest(
        manifest,
        paths_without_row_revision,
        check_audio=False,
        known_part_a_revisions=reference_index,
        default_part_a_revision="dataset-revision-xyz",
    )
    wrong_default = validate_manifest(
        manifest,
        paths_without_row_revision,
        check_audio=False,
        known_part_a_revisions=reference_index,
        default_part_a_revision="other-revision",
    )

    assert "no row-level source_revision" in no_default.entries[0].errors[0]
    assert correct_default.valid_count == 1
    assert "does not match revision" in wrong_default.entries[0].errors[0]
    # Run-level provenance remains separate from the optional row field.
    parsed = next(iter_pairs(manifest, paths_without_row_revision))
    assert parsed.source_revision is None


@pytest.mark.parametrize(
    ("logical_field", "replacement"),
    [
        ("bulbul_model", "bulbul:v2"),
        ("bulbul_voice", "other"),
        ("bulbul_language_code", "hi-IN"),
        ("bulbul_sample_rate", 22_050),
        ("bulbul_pace", float("inf")),
        ("bulbul_temperature", float("nan")),
    ],
)
def test_bulbul_scalars_are_required_and_validated(tmp_path, logical_field, replacement):
    row = make_row()
    path = FIELDS[logical_field].split(".")
    nested = row
    for segment in path[:-1]:
        nested = nested[segment]
    nested[path[-1]] = replacement
    manifest = tmp_path / "pairs.jsonl"
    write_manifest(manifest, row)

    report = validate_manifest(manifest, FIELDS, check_audio=False)

    assert report.error_count == 1
    assert logical_field in report.entries[0].errors[0]


def test_target_text_and_all_required_logical_paths_are_required(tmp_path):
    with pytest.raises(ValueError, match="target_text"):
        FieldPaths.from_mapping({key: value for key, value in FIELDS.items() if key != "target_text"})

    row = make_row()
    row["translation"]["english"] = "  "
    manifest = tmp_path / "pairs.jsonl"
    write_manifest(manifest, row)

    report = validate_manifest(manifest, FIELDS, check_audio=False)

    assert "target_text must be a non-empty string" in report.entries[0].errors[0]


@pytest.mark.parametrize(
    ("first", "second", "expected_error"),
    [
        ({"begin": 0.3, "finish": 0.7}, {"begin": 0.2, "finish": 0.8}, "earlier than"),
        ({"begin": -0.1, "finish": 0.2}, {"begin": 0.3, "finish": 0.4}, "start must be >= 0"),
        ({"begin": 0.3, "finish": 0.3}, {"begin": 0.4, "finish": 0.5}, "end must be greater"),
        ({"begin": float("nan"), "finish": 0.7}, {"begin": 0.8, "finish": 0.9}, "must be finite"),
    ],
)
def test_target_word_timestamps_must_be_finite_nonnegative_and_ordered(
    tmp_path, first, second, expected_error
):
    row = make_row()
    row["alignment"]["tokens"][0]["timing"] = first
    row["alignment"]["tokens"][1]["timing"] = second
    manifest = tmp_path / "pairs.jsonl"
    write_manifest(manifest, row)

    report = validate_manifest(manifest, FIELDS, check_audio=False)

    assert report.error_count == 1
    assert expected_error in report.entries[0].errors[0]


def test_missing_local_audio_is_reported_without_fetching(tmp_path):
    manifest = tmp_path / "pairs.jsonl"
    write_manifest(manifest, make_row("absent-source.wav", "absent-target.wav"))

    report = validate_manifest(manifest, FIELDS)

    assert report.error_count == 1
    assert len(report.missing_files) == 2
    assert all("missing" in error for error in report.entries[0].errors)
    assert not report.entries[0].source_audio.valid


def test_remote_audio_uri_is_rejected_as_local_path(tmp_path):
    manifest = tmp_path / "pairs.jsonl"
    write_manifest(manifest, make_row("hf://datasets/example/audio.wav", "target.wav"))

    report = validate_manifest(manifest, FIELDS, check_audio=False)

    assert report.error_count == 1
    assert "remote references are not fetched" in report.entries[0].errors[0]


def test_target_spans_must_fit_actual_target_duration(tmp_path):
    write_wav(tmp_path / "src.wav", np.full(24_000, 0.1, dtype=np.float32))
    write_wav(tmp_path / "tgt.wav", np.full(24_000, 0.1, dtype=np.float32))
    row = make_row()
    row["alignment"]["tokens"][1]["timing"]["finish"] = 1.2
    manifest = tmp_path / "pairs.jsonl"
    write_manifest(manifest, row)

    report = validate_manifest(manifest, FIELDS)

    assert report.error_count == 1
    assert "after target audio duration" in report.entries[0].errors[0]


def test_clipping_is_flagged_or_rejected_by_configuration(tmp_path):
    path = tmp_path / "clipped.wav"
    samples = np.array([0.1, 1.0, -1.0], dtype=np.float32)
    write_wav(path, samples)

    flagged = inspect_audio(path, AudioValidationConfig(clipping_policy="flag"))
    rejected = inspect_audio(path, AudioValidationConfig(clipping_policy="reject"))

    assert flagged.valid
    assert flagged.clipped_samples == 2
    assert flagged.sample_count == 3
    assert flagged.rms == pytest.approx(np.sqrt(np.mean(np.square([0.1, 1.0, -1.0]))), abs=0.001)
    assert flagged.peak == pytest.approx(1.0)
    assert flagged.warnings
    assert not rejected.valid
    assert rejected.errors


def test_near_silent_audio_is_reported_without_editing(tmp_path):
    path = tmp_path / "near-silent.wav"
    samples = np.zeros(24_000, dtype=np.float32)
    samples[1_000] = 2e-6
    write_wav(path, samples)

    result = inspect_audio(path)

    assert result.valid
    assert result.peak == pytest.approx(0.0, abs=1e-5)
    assert any("near-silence" in message for message in result.warnings)


def test_exact_format_mismatches_are_not_corrected(tmp_path):
    path = tmp_path / "stereo-16k.wav"
    write_wav(path, np.zeros((1_600, 2), dtype=np.float32), sample_rate=16_000)

    result = inspect_audio(path)

    assert not result.valid
    assert result.sample_rate == 16_000
    assert result.channels == 2
    assert result.duration_seconds == pytest.approx(0.1)
    assert any("sample rate" in message for message in result.errors)
    assert any("channel" in message for message in result.errors)


def test_non_finite_float_waveform_is_rejected(tmp_path):
    path = tmp_path / "non-finite.wav"
    sf.write(path, np.array([0.0, np.nan, 0.1], dtype=np.float32), 24_000, subtype="FLOAT")

    result = inspect_audio(path)

    assert not result.valid
    assert result.finite is False
    assert any("non-finite" in message for message in result.errors)


def test_empty_audio_is_an_error(tmp_path):
    path = tmp_path / "empty.wav"
    sf.write(path, np.array([], dtype=np.float32), 24_000, subtype="PCM_16")

    result = inspect_audio(path)

    assert not result.valid
    assert result.frames == 0
    assert result.sample_count == 0
    assert result.rms is None
    assert result.peak is None
    assert "audio file is empty" in result.errors


def test_source_duration_limit_does_not_apply_to_target(tmp_path):
    source_path = tmp_path / "source.wav"
    target_path = tmp_path / "target.wav"
    write_wav(source_path, np.zeros(24_000 * 60, dtype=np.float32))
    write_wav(target_path, np.zeros(24_000 * 61, dtype=np.float32))
    manifest = tmp_path / "pairs.jsonl"
    write_manifest(manifest, make_row(str(source_path), str(target_path)))

    at_limit = validate_manifest(manifest, FIELDS)
    assert at_limit.valid_count == 1
    assert at_limit.entries[0].target_audio.duration_seconds == pytest.approx(61.0)

    write_wav(source_path, np.zeros(24_000 * 60 + 1, dtype=np.float32))
    above_limit = validate_manifest(manifest, FIELDS)
    assert above_limit.error_count == 1
    assert any("source_audio duration" in error for error in above_limit.entries[0].errors)
