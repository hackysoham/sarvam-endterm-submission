"""Evaluation-input path: supplied transcripts, and an export that reproduces released lines."""
from __future__ import annotations

import json

from src.schema import ClipResult
from src.transcripts import given_transcript_inputs, load_transcripts, words_from_transcript
from scripts.export_manifest import to_manifest_record


def test_words_strip_edge_punctuation_only():
    text = 'हेलो! मैं, "राम" बोल रहा हूँ। क्या आप (कल) आएँगे?'
    assert words_from_transcript(text) == ["हेलो", "मैं", "राम", "बोल", "रहा", "हूँ", "क्या", "आप", "कल", "आएँगे"]


def test_given_transcript_keeps_text_and_feeds_bare_words():
    hi, transcript = given_transcript_inputs("नमस्ते, आप कैसे हैं?")
    assert hi == "नमस्ते, आप कैसे हैं?"
    assert transcript.text == "नमस्ते आप कैसे हैं"


def test_load_transcripts_from_released_manifest(tmp_path):
    rec = {"id": "public_x_1", "audio": "source_audio/public/c/AB_01.wav",
           "sentences": [{"hi_text": "एक दो।"}]}
    p = tmp_path / "m.jsonl"
    p.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    assert load_transcripts(p)["AB_01"] == "एक दो।"


def test_export_with_metadata_reproduces_released_line(tmp_path):
    released = {
        "id": "public_x_1", "audio": "source_audio/public/c/AB_01.wav", "duration": 1.234,
        "source": {"corpus": "c", "source_file": "AB_01.wav", "start": 0.0, "end": 1.234, "synthetic": False},
        "sentences": [{"hi_text": "एक दो।", "hi_start": 0.1, "hi_end": 0.9, "en_text": "One two.", "en_alt": []}],
        "hi_words": [{"w": "एक", "start": 0.1, "end": 0.4}, {"w": "दो", "start": 0.5, "end": 0.9}],
        "translation_method": "nmt", "speaker_id": "S1",
    }
    p = tmp_path / "m.jsonl"
    p.write_text(json.dumps(released, ensure_ascii=False) + "\n", encoding="utf-8")
    record = ClipResult.model_validate({
        "id": "AB_01", "audio": "outputs/preprocessed/AB_01.wav", "duration": 1.23,
        "source": {"corpus": "general", "source_file": "AB_01.wav", "start": 0.0, "end": 1.23},
        "sentences": [{"hi_text": "एक दो।", "hi_working": "एक दो।", "hi_start": 0.1, "hi_end": 0.9,
                       "en_text": "One two.", "en_alt": []}],
        "hi_words": released["hi_words"], "translation_method": "nmt",
    })
    out = to_manifest_record(record, 1.234)
    assert out["id"] == "AB_01"
    assert out["audio"] == "audio/AB_01.wav"
    assert out["sentences"][0]["hi_text"] == released["sentences"][0]["hi_text"]
    assert out["hi_words"] == released["hi_words"]
