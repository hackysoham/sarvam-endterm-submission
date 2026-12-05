from __future__ import annotations

import json

from src.schema import ClipResult, SentenceOut, SourceMetadata, WordOut


def test_clip_result_schema() -> None:
    result = ClipResult(
        id="rec-000123",
        audio="audio/rec-000123.wav",
        duration=41.36,
        speaker_id="spk-0042",
        source=SourceMetadata(
            corpus="indicvoices",
            source_file="indicvoices_raw_01.wav",
            start=132.48,
            end=173.84,
            synthetic=False,
        ),
        sentences=[
            SentenceOut(
                hi_text="नमस्ते, दुनिया!",
                hi_start=0.42,
                hi_end=4.10,
                en_text="Hello world.",
                en_alt=["Hi world.", "Greetings world."],
            ),
        ],
        hi_words=[
            WordOut(w="नमस्ते", start=0.42, end=0.71),
            WordOut(w="दुनिया", start=0.72, end=1.10),
        ],
        translation_method="indictrans2",
    )

    raw = result.model_dump_json(indent=2)
    parsed = json.loads(raw)

    assert parsed["id"] == "rec-000123"
    assert parsed["audio"] == "audio/rec-000123.wav"
    assert parsed["duration"] == 41.36
    assert parsed["speaker_id"] == "spk-0042"
    assert parsed["source"]["corpus"] == "indicvoices"
    assert parsed["source"]["synthetic"] is False

    # Ensure no non-standard keys exist
    assert "hi_punctuated" not in parsed
    assert "hi_text_whisper" not in parsed
    assert "hi_punctuated" not in parsed["sentences"][0]
    assert "hi_text_whisper" not in parsed["sentences"][0]

    assert len(parsed["sentences"]) == 1
    assert parsed["sentences"][0]["hi_text"] == "नमस्ते, दुनिया!"
    assert parsed["sentences"][0]["hi_start"] == 0.42
    assert parsed["sentences"][0]["hi_end"] == 4.10
    assert parsed["sentences"][0]["en_text"] == "Hello world."
    assert parsed["sentences"][0]["en_alt"] == ["Hi world.", "Greetings world."]
    assert len(parsed["hi_words"]) == 2
    assert parsed["hi_words"][0]["w"] == "नमस्ते"
    assert parsed["translation_method"] == "indictrans2"

    # Ensure Devanagari is preserved (not ASCII-escaped)
    assert "नमस्ते" in raw

    # Validate round-trip
    ClipResult.model_validate(parsed)


def test_schema_keys_conform_to_ps_5_2() -> None:
    result = ClipResult(
        id="test-001",
        audio="test.wav",
        duration=1.0,
        source=SourceMetadata(
            corpus="test",
            source_file="test.wav",
            start=0.0,
            end=1.0,
            synthetic=False,
        ),
        sentences=[],
        hi_words=[],
    )
    keys = set(json.loads(result.model_dump_json()).keys())
    expected = {
        "id", "audio", "duration", "speaker_id", "source", "sentences", "hi_words", "translation_method",
    }
    assert keys == expected
