import json

import pytest
import torch

from sarvam_lora_sft.token_cache import (
    TokenCacheMetadata,
    cache_key_for,
    load_token_cache,
    save_token_cache,
)


def _metadata(**changes):
    fields = {
        "pair_id": "pair-001",
        "part_a_id": "part-a-007",
        "source_audio_sha256": "a" * 64,
        "target_audio_sha256": "b" * 64,
        "part_a_manifest_sha256": "c" * 64,
        "target_text_sha256": "d" * 64,
        "target_word_timing_sha256": "e" * 64,
        "base_checkpoint_revision": "base-checkpoint@rev-1",
        "mimi_checkpoint_revision": "mimi-checkpoint@rev-1",
        "tokenizer_revision": "tokenizer@rev-2",
        "preprocessing_config": {"sample_rate": 24_000, "channels": 1},
        "codebook_count": 4,
        "frame_rate": 12.5,
        "code_version": "mimi-codes-v1",
    }
    fields.update(changes)
    return TokenCacheMetadata(**fields)


def _payload():
    return {
        "source_codes": torch.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]),
        "target_codes": torch.tensor([[4, 3], [2, 1], [0, 5], [6, 7]]),
        "source_lengths": torch.tensor([3]),
        "target_lengths": torch.tensor([2]),
        "durations": torch.tensor([0.12, 0.08], dtype=torch.float32),
        "text_tokens": torch.tensor([12, 34, 56], dtype=torch.int32),
        "text_frame_indices": torch.tensor([0, 2, 4], dtype=torch.int32),
        "target_word_times": torch.tensor(
            [[0.0, 0.12], [0.15, 0.2]], dtype=torch.float32
        ),
        "target_word_layout": torch.tensor([[0, 1], [1, 1]], dtype=torch.int32),
    }


def test_round_trip_hit_returns_long_codes_and_keeps_payload_in_temp_dir(tmp_path):
    metadata = _metadata()
    payload = _payload()
    assert load_token_cache(tmp_path, metadata) is None

    path = save_token_cache(tmp_path, metadata, **payload)
    entry = load_token_cache(tmp_path, metadata)

    assert entry is not None
    assert path.parent == tmp_path
    assert path.suffix == ".safetensors"
    assert entry.source_codes.dtype == torch.long
    assert entry.target_codes.dtype == torch.long
    torch.testing.assert_close(entry.source_codes, payload["source_codes"])
    torch.testing.assert_close(entry.target_codes, payload["target_codes"])
    torch.testing.assert_close(entry.source_lengths, payload["source_lengths"])
    torch.testing.assert_close(entry.target_lengths, payload["target_lengths"])
    torch.testing.assert_close(
        entry.durations, payload["durations"].to(dtype=torch.float64)
    )
    assert entry.text_tokens.dtype == torch.long
    assert entry.text_frame_indices.dtype == torch.long
    torch.testing.assert_close(entry.text_tokens, payload["text_tokens"].long())
    torch.testing.assert_close(
        entry.text_frame_indices, payload["text_frame_indices"].long()
    )
    torch.testing.assert_close(
        entry.target_word_times, payload["target_word_times"].double()
    )
    torch.testing.assert_close(
        entry.target_word_layout, payload["target_word_layout"].long()
    )
    assert entry.metadata.pair_id == "pair-001"
    assert entry.metadata.part_a_id == "part-a-007"
    assert entry.cache_key == cache_key_for(metadata)
    assert path.with_suffix(".json").is_file()


@pytest.mark.parametrize(
    "changed",
    [
        {"pair_id": "pair-002"},
        {"part_a_id": "part-a-008"},
        {"source_audio_sha256": "d" * 64},
        {"target_audio_sha256": "e" * 64},
        {"part_a_manifest_sha256": "f" * 64},
        {"target_text_sha256": "1" * 64},
        {"target_word_timing_sha256": "2" * 64},
        {"base_checkpoint_revision": "base-checkpoint@rev-3"},
        {"mimi_checkpoint_revision": "mimi-checkpoint@rev-3"},
        {"tokenizer_revision": "tokenizer@rev-4"},
        {"preprocessing_config": {"sample_rate": 16_000, "channels": 1}},
        {"codebook_count": 8},
        {"frame_rate": 25.0},
        {"code_version": "mimi-codes-v2"},
    ],
)
def test_every_key_metadata_field_invalidates_the_cache(tmp_path, changed):
    metadata = _metadata()
    save_token_cache(tmp_path, metadata, **_payload())

    changed_metadata = _metadata(**changed)
    assert cache_key_for(changed_metadata) != cache_key_for(metadata)
    assert load_token_cache(tmp_path, changed_metadata) is None


@pytest.mark.parametrize(
    ("codes", "error", "message"),
    [
        (torch.tensor([[0.0], [1.0], [2.0], [3.0]]), TypeError, "integer dtype"),
        (torch.tensor([[0], [1], [2], [32768]]), ValueError, "int16 range"),
        (torch.tensor([[-1], [1], [2], [3]]), ValueError, "int16 range"),
    ],
)
def test_code_dtype_and_range_are_validated_before_storage(
    tmp_path, codes, error, message
):
    payload = _payload()
    payload["source_codes"] = codes

    with pytest.raises(error, match=message):
        save_token_cache(tmp_path, _metadata(), **payload)

    assert list(tmp_path.iterdir()) == []


def test_codebook_dimension_must_match_metadata(tmp_path):
    payload = _payload()
    payload["target_codes"] = torch.zeros(3, 2, dtype=torch.long)

    with pytest.raises(ValueError, match="codebook dimension 4"):
        save_token_cache(tmp_path, _metadata(), **payload)


def test_optional_text_artifacts_can_be_absent(tmp_path):
    payload = _payload()
    payload.pop("text_tokens")
    payload.pop("text_frame_indices")
    payload.pop("target_word_times")
    payload.pop("target_word_layout")
    metadata = _metadata()

    save_token_cache(tmp_path, metadata, **payload)
    entry = load_token_cache(tmp_path, metadata)

    assert entry is not None
    assert entry.text_tokens is None
    assert entry.text_frame_indices is None
    assert entry.target_word_times is None
    assert entry.target_word_layout is None


@pytest.mark.parametrize(
    ("updates", "error", "message"),
    [
        ({"text_frame_indices": None}, ValueError, "both be provided"),
        (
            {"text_frame_indices": torch.tensor([1, 2])},
            ValueError,
            "same length",
        ),
        (
            {"text_tokens": torch.tensor([1.0, 2.0])},
            TypeError,
            "integer dtype",
        ),
        (
            {"text_tokens": torch.tensor([1, -2, 3])},
            ValueError,
            "non-negative",
        ),
        (
            {"text_frame_indices": torch.tensor([-1, 2, 4])},
            ValueError,
            "non-negative",
        ),
        (
            {"target_word_times": torch.tensor([[-0.1, 0.1]])},
            ValueError,
            "non-negative",
        ),
        (
            {"target_word_times": torch.tensor([[0.0, 0.1, 0.2]])},
            ValueError,
            "shape \\[N, 2\\]",
        ),
        (
            {"target_word_times": torch.tensor([[0.2, 0.1]])},
            ValueError,
            "end times must be >=",
        ),
        (
            {"target_word_times": torch.tensor([[0.0, float("inf")]])},
            ValueError,
            "must be finite",
        ),
        (
            {"target_word_layout": torch.tensor([[0, 0]])},
            ValueError,
            "piece counts must be positive",
        ),
        (
            {"target_word_layout": torch.tensor([[-1, 1]])},
            ValueError,
            "non-negative",
        ),
    ],
)
def test_optional_artifact_shapes_dtypes_and_ranges_are_validated(
    tmp_path, updates, error, message
):
    payload = _payload()
    payload.update(updates)

    with pytest.raises(error, match=message):
        save_token_cache(tmp_path, _metadata(), **payload)

    assert list(tmp_path.iterdir()) == []


def test_sidecar_metadata_mismatch_is_a_miss(tmp_path):
    metadata = _metadata()
    path = save_token_cache(tmp_path, metadata, **_payload())
    sidecar_path = path.with_suffix(".json")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sidecar["metadata"]["tokenizer_revision"] = "stale"
    sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")

    assert load_token_cache(tmp_path, metadata) is None


def test_cache_uses_safetensors_not_pickle_or_model_loading(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("pickle/model loading must not be used")

    monkeypatch.setattr(torch, "load", forbidden)
    metadata = _metadata()
    path = save_token_cache(tmp_path, metadata, **_payload())

    assert path.read_bytes()[:4] != b"PK\x03\x04"
    assert load_token_cache(tmp_path, metadata) is not None
