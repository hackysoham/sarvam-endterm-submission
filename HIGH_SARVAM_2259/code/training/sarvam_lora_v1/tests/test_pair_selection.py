import json
from pathlib import Path

import pytest

from sarvam_lora_sft.pair_selection import (
    PairSelectionError,
    prepare_pair_manifest,
)


PART_A_REVISION = "a" * 40
PART_B_REVISION = "b" * 40


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def make_inputs(tmp_path: Path, *, valid_count=3):
    hindi_path = tmp_path / "part_a" / "manifest.jsonl"
    metadata_dir = tmp_path / "part_b" / "_meta"
    alignments_dir = tmp_path / "part_b" / "_meta_alignments"
    alignment_manifest_path = tmp_path / "part_b" / "_meta_alignments" / "manifest.json"
    synthesis_path = tmp_path / "part_b" / "config.json"
    hindi_rows = []
    metadata_rows = []
    alignment_rows = []

    for index in range(valid_count + 2):
        record_id = f"pair-{index:04d}"
        is_mismatch = index == valid_count
        is_zero_width = index == valid_count + 1
        text = "Different text" if is_mismatch else "Hello there"
        words = [
            {"word": "Hello", "start": 0.1, "end": 0.3},
            {
                "word": "there",
                "start": 0.3 if is_zero_width else 0.4,
                "end": 0.3 if is_zero_width else 0.7,
            },
        ]
        hindi_rows.append(
            {
                "id": record_id,
                "audio": f"source_audio/{record_id}.wav",
                "duration": 10.0,
                "source": {"corpus": "test-corpus"},
                "sentences": [
                    {"hi_text": "नमस्ते", "en_text": "Hello there"}
                ],
            }
        )
        metadata_rows.append(
            {
                "id": record_id,
                "file_name": f"english_target_audio_silence_corrected/{record_id}.wav",
                "duration": 1.0,
                "words": words,
                "flag": "ok",
            }
        )
        alignment_rows.append(
            {
                "id": record_id,
                "file_name": f"english_target_audio_silence_corrected/{record_id}.wav",
                "duration": 1.0,
                "en_text": text,
                "words": words,
                "num_words": len(words),
                "status": "success",
            }
        )

    write_jsonl(hindi_path, hindi_rows)
    write_jsonl(metadata_dir / "shard_0000.jsonl", metadata_rows)
    write_jsonl(alignments_dir / "shard_0000.jsonl", alignment_rows)
    write_json(
        alignment_manifest_path,
        {
            "status": "complete",
            "dataset": {"repo_id": "team2-2-59/sarvam-midterm-dataset"},
        },
    )
    write_json(
        synthesis_path,
        {
            "bulbul": {
                "model": "bulbul:v3",
                "speaker": "shubh",
                "language_code": "en-IN",
                "speech_sample_rate": 24_000,
                "pace": 1.0,
                "temperature": 0.7,
            }
        },
    )
    return {
        "hindi_manifest": hindi_path,
        "english_metadata_dir": metadata_dir,
        "english_alignments_dir": alignments_dir,
        "english_alignment_manifest": alignment_manifest_path,
        "english_synthesis_config": synthesis_path,
    }


def select(inputs, output, *, sample_size=2, seed=42):
    return prepare_pair_manifest(
        **inputs,
        output_path=output,
        part_a_revision=PART_A_REVISION,
        part_b_revision=PART_B_REVISION,
        sample_size=sample_size,
        seed=seed,
    )


def test_pair_selection_is_seeded_and_writes_reproducible_provenance(tmp_path):
    inputs = make_inputs(tmp_path)

    first_output = tmp_path / "first" / "pairs.jsonl"
    second_output = tmp_path / "second" / "pairs.jsonl"
    first_summary = select(inputs, first_output)
    second_summary = select(inputs, second_output)
    first_reference = first_output.with_name(
        f"{first_output.stem}.part_a_reference.jsonl"
    )
    first_rows = [
        json.loads(line)
        for line in first_output.read_text(encoding="utf-8").splitlines()
    ]
    second_rows = [
        json.loads(line)
        for line in second_output.read_text(encoding="utf-8").splitlines()
    ]

    assert [row["id"] for row in first_rows] == [row["id"] for row in second_rows]
    assert first_summary["selection"]["selected_ids"] == [
        row["id"] for row in first_rows
    ]
    reference_rows = [
        json.loads(line)
        for line in first_reference.read_text(encoding="utf-8").splitlines()
    ]
    assert len(reference_rows) == 2
    assert reference_rows[0] == {
        "id": first_rows[0]["id"],
        "audio": first_rows[0]["part_a"]["audio"],
    }
    assert first_summary["selection"]["eligible"] == 3
    assert first_summary["join"]["key"] == "id"
    assert first_summary["target_dataset"]["synthesis_config_sha256"]
    assert set(first_summary["input_shards_sha256"]) == {
        "metadata/shard_0000.jsonl",
        "alignments/shard_0000.jsonl",
    }
    assert first_summary["exclusion_counts_nonexclusive"] == {
        "english_transcript_mismatch": 1,
        "invalid_word_spans": 1,
    }
    assert first_summary["audio_validation"].startswith("not performed")
    assert (first_output.parent / first_summary["output"]["summary"]).is_file()
    assert first_summary["part_a_reference"]["records"] == 2
    assert first_summary["part_a_reference"]["sha256"]

    pair = first_rows[0]
    assert pair["part_a"]["record_id"] == pair["id"]
    assert pair["part_a"]["revision"] == PART_A_REVISION
    assert pair["part_b"]["revision"] == PART_B_REVISION
    assert pair["part_b"]["en_text"] == "Hello there"
    assert pair["synthesis"]["temperature"] == 0.7
    assert pair["selection"]["seed"] == 42


def test_pair_selection_refuses_to_overwrite_without_explicit_opt_in(tmp_path):
    inputs = make_inputs(tmp_path)
    output = tmp_path / "pairs.jsonl"
    select(inputs, output, sample_size=1)

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        select(inputs, output, sample_size=1)


def test_pair_selection_fails_when_strict_sample_is_too_large(tmp_path):
    inputs = make_inputs(tmp_path)

    with pytest.raises(PairSelectionError, match="only 3 pass"):
        select(inputs, tmp_path / "pairs.jsonl", sample_size=4)


def test_pair_selection_requires_complete_alignment_manifest(tmp_path):
    inputs = make_inputs(tmp_path)
    write_json(
        inputs["english_alignment_manifest"],
        {"status": "running", "dataset": {"repo_id": "team2-2-59/sarvam-midterm-dataset"}},
    )

    with pytest.raises(PairSelectionError, match="not marked complete"):
        select(inputs, tmp_path / "pairs.jsonl", sample_size=1)


def test_repair_policy_keeps_zero_width_record_without_moving_starts(tmp_path):
    inputs = make_inputs(tmp_path)
    output = tmp_path / "pairs.jsonl"
    summary = prepare_pair_manifest(
        **inputs,
        output_path=output,
        part_a_revision=PART_A_REVISION,
        part_b_revision=PART_B_REVISION,
        sample_size=None,
        word_span_policy="repair",
    )
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert summary["selection"]["eligible"] == 4
    assert summary["exclusion_counts_nonexclusive"] == {"english_transcript_mismatch": 1}
    assert summary["word_span_repairs"] == {
        "eligible_records_repaired": 1,
        "eligible_words_repaired": 1,
    }
    assert summary["selection_version"].endswith("+repaired-spans")
    repaired = next(row for row in rows if row["id"] == "pair-0004")
    assert repaired["part_b"]["word_span_repairs"] == 1
    there = repaired["part_b"]["words"][1]
    assert there["start"] == 0.3
    assert there["end"] == pytest.approx(0.34)


def test_repair_policy_still_rejects_start_outside_clip(tmp_path):
    from sarvam_lora_sft.pair_selection import _repair_word_spans

    assert _repair_word_spans([{"word": "a", "start": 1.0, "end": 1.2}], 1.0, 0.04) is None
    assert _repair_word_spans(
        [{"word": "a", "start": 0.5, "end": 0.6}, {"word": "b", "start": 0.4, "end": 0.6}],
        1.0,
        0.04,
    ) is None
    words, changes = _repair_word_spans(
        [{"word": "a", "start": 0.98, "end": 1.5}], 1.0, 0.04
    )
    assert changes == 1 and words[0]["end"] == 1.0


def test_causal_filter_drops_targets_that_finish_before_the_speaker(tmp_path):
    inputs = make_inputs(tmp_path)
    hindi_path = inputs["hindi_manifest"]
    rows = [json.loads(line) for line in hindi_path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        # English words span 0.1-0.7s; pair-0000 speaks Hindi until 0.9s.
        last_end = 0.9 if row["id"] == "pair-0000" else 0.5
        row["hi_words"] = [{"w": "नमस्ते", "start": 0.05, "end": last_end}]
    rows[1].pop("hi_words")
    write_jsonl(hindi_path, rows)

    summary = prepare_pair_manifest(
        **inputs,
        output_path=tmp_path / "pairs.jsonl",
        part_a_revision=PART_A_REVISION,
        part_b_revision=PART_B_REVISION,
        sample_size=None,
        causal_filter=True,
    )
    assert summary["selection"]["eligible"] == 1
    assert summary["exclusion_counts_nonexclusive"]["target_ends_before_source_speech"] == 1
    assert summary["exclusion_counts_nonexclusive"]["missing_hindi_word_times"] == 1
    assert summary["selection_options"]["causal_filter"] is True
