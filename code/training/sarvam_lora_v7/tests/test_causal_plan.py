"""Causal plan integration: pair building, apply_plan before Mimi, frame_placement text."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from sarvam_lora_sft.causal_offset import apply_plan, shift_words
from sarvam_lora_sft.causal_pairs import BULBUL_SETTINGS, build_pair_manifest, token_timings
from sarvam_lora_sft.data import load_target_waveform
from sarvam_lora_sft.frame_placement import plan_placement
from sarvam_lora_sft.manifest import PairRecord, plan_added_seconds
from sarvam_lora_sft.stage_audio import stage_selected_audio
from sarvam_lora_sft.text_alignment import TextAlignmentConfig, align_sentencepiece_words


# ------------------------------------------------------------------ token timings
def test_tokens_keep_original_text_and_take_words_out_times():
    words_out = [
        {"word": "pay", "start": 1.0, "end": 1.2},
        {"word": "twenty", "start": 1.3, "end": 1.5},
        {"word": "five", "start": 1.5, "end": 1.7},
        {"word": "now", "start": 1.9, "end": 2.1},
    ]
    timings, interpolated = token_timings("Pay 25 now.", words_out, 3.0)
    assert interpolated == 0
    assert [t["word"] for t in timings] == ["Pay", "25", "now."]  # en_text.split()
    assert timings[1] == {"word": "25", "start": 1.3, "end": 1.7}  # first.start / last.end


def test_unmatched_token_is_interpolated_between_neighbours():
    words_out = [{"word": "hello", "start": 0.5, "end": 0.8}, {"word": "world", "start": 1.4, "end": 1.9}]
    timings, interpolated = token_timings("hello ☃ world", words_out, 2.5)
    assert interpolated == 1
    assert timings[1] == {"word": "☃", "start": 0.8, "end": 1.4, "interpolated": True}
    none, reason = token_timings("☃ ☃", words_out, 2.5)
    assert none is None and reason == "no_token_matched"


# ------------------------------------------------------------------ pair builder
def _write_jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def test_builder_keeps_ok_rows_and_records_gate_fields(tmp_path):
    split = [
        {"id": f"r{i}", "duration": 4.0,
         "hindi": {"audio_path": f"src/r{i}.wav"},
         "english": {"audio_path": f"en/r{i}.wav", "text": "hello world", "duration": 2.0}}
        for i in range(3)
    ]
    plan = []
    for i, status in enumerate(["ok", "drop_long_pause", "ok"]):
        plan.append({
            "id": f"r{i}", "file_name": f"en/r{i}.wav", "status": status,
            "policy": {"mode": "splice", "lookahead": 1, "margin": 0.24},
            "head_frames": 2, "head_s": 0.16, "insertions": [[0.9, 3]], "added_s": 0.4,
            "en_first_start_s": 0.66, "hi_speech_end_s": 1.5, "tail_lag_s": 0.4,
            "duration_out_s": 2.4, "unmatched_tokens": 0,
            "words_out": [{"word": "hello", "start": 0.66, "end": 0.96},
                          {"word": "world", "start": 1.4, "end": 1.9}],
        })
    _write_jsonl(tmp_path / "split.jsonl", split)
    _write_jsonl(tmp_path / "plan.jsonl", plan)
    summary = build_pair_manifest(
        split_manifest=tmp_path / "split.jsonl", plan_path=tmp_path / "plan.jsonl",
        output=tmp_path / "out" / "train_pairs.jsonl", split_name="train",
        hindi_repo="team2-2-59/sarvam-midterm-dataset", hindi_revision="h",
        english_repo="samplergugu/sarvam-checkpoint-ft-pairs", english_revision="e",
    )
    assert summary["pairs"] == 2 and summary["counts"]["drop_plan_drop_long_pause"] == 1
    row = json.loads((tmp_path / "out" / "train_pairs.jsonl").read_text().splitlines()[0])
    assert row["part_a"]["record_id"] == "r0"
    assert row["part_b"]["en_text"] == "hello world"
    assert row["synthesis"] == BULBUL_SETTINGS
    assert row["part_b"]["plan"]["head_s"] == 0.16 and row["part_b"]["plan"]["insertions"] == [[0.9, 3]]
    assert row["part_b"]["plan"]["policy"] == {"mode": "splice", "lookahead": 1, "margin": 0.24}
    assert row["part_b"]["words_out"] == plan[0]["words_out"]
    assert row["part_b"]["repo"] == "samplergugu/sarvam-checkpoint-ft-pairs"


def test_builder_refuses_a_plan_made_with_other_settings(tmp_path):
    _write_jsonl(tmp_path / "split.jsonl", [])
    _write_jsonl(tmp_path / "plan.jsonl", [{"id": "x", "status": "ok",
                                            "policy": {"mode": "splice", "lookahead": 2, "margin": 0.25}}])
    with pytest.raises(ValueError, match="not the expected"):
        build_pair_manifest(
            split_manifest=tmp_path / "split.jsonl", plan_path=tmp_path / "plan.jsonl",
            output=tmp_path / "o.jsonl", split_name="train", hindi_repo="a", hindi_revision="b",
            english_repo="c", english_revision="d",
        )


# ------------------------------------------------------------------ apply_plan before Mimi
def test_target_waveform_is_padded_by_the_plan(tmp_path):
    wav = tmp_path / "en.wav"
    y = (0.3 * np.sin(np.arange(24000) / 10)).astype(np.float32)
    sf.write(wav, y, 24000, subtype="PCM_16")
    plan = {"head_frames": 2, "insertions": [[0.5, 3]]}
    pair = PairRecord(
        pair_id="p", part_a_record_id="p", source_revision=None, source_audio=wav, target_audio=wav,
        target_text="x", target_words=(), bulbul_model="bulbul:v3", bulbul_voice="shubh",
        bulbul_language_code="en-IN", bulbul_sample_rate=24000, bulbul_pace=1.0,
        bulbul_temperature=0.7, line_number=1, target_plan=plan,
    )
    out = load_target_waveform(pair).reshape(-1).numpy()
    assert len(out) == 24000 + 5 * 1920
    assert plan_added_seconds(plan) == pytest.approx(0.4)
    assert np.all(out[: 2 * 1920] == 0)  # head silence
    original = sf.read(wav, dtype="float32")[0]
    expected = apply_plan(original, 24000, plan)
    np.testing.assert_array_equal(out, expected)
    # the inserted silence sits exactly at the plan's cut
    cut = int(round(0.5 * 24000)) + 2 * 1920
    assert np.all(out[cut: cut + 3 * 1920] == 0)


def test_shifted_word_times_follow_the_same_plan():
    plan = {"head_frames": 2, "insertions": [[0.5, 3]]}
    words = [{"word": "a", "start": 0.1, "end": 0.3}, {"word": "b", "start": 0.6, "end": 0.9}]
    shifted = shift_words(words, plan)
    assert shifted[0]["start"] == pytest.approx(0.1 + 0.16)
    assert shifted[1]["start"] == pytest.approx(0.6 + 0.4)


# ------------------------------------------------------------------ frame_placement text placement
@dataclass
class _Piece:
    id: int
    begin: int
    end: int


@dataclass
class _Proto:
    pieces: tuple


class _WordTokenizer:
    """One piece per character group: word 'big' becomes 2 pieces to test spill."""

    def encode(self, text, *, out_type):
        pieces, offset, next_id = [], 0, 10
        for word in text.split(" "):
            begin = text.index(word, offset)
            if word == "big":
                pieces += [_Piece(next_id, begin, begin + 2), _Piece(next_id + 1, begin + 2, begin + 3)]
                next_id += 2
            else:
                pieces.append(_Piece(next_id, begin, begin + len(word)))
                next_id += 1
            offset = begin + len(word)
        return _Proto(tuple(pieces))

    def eos_id(self):
        return 2


@dataclass
class _Span:
    start: float
    end: float
    text: str | None = None


def test_frame_placement_uses_round_and_spills_extra_pieces():
    config = TextAlignmentConfig(collision_policy="frame_placement")
    spans = [_Span(0.18, 0.30, "hi"), _Span(0.30, 0.38, "big"), _Span(0.38, 0.6, "dog")]
    alignment = align_sentencepiece_words(_WordTokenizer(), "hi big dog", spans, 12, config=config)
    expected_f0 = [e["f0"] for e in plan_placement(
        [{"word": s.text, "start": s.start, "end": s.end} for s in spans])[0]]
    assert expected_f0 == [2, 4, 5]  # round(0.18/0.08)=2 (floor would give 2 too); round(0.30/.08)=4
    starts = [w.frame_start for w in alignment.words]
    # 'big' has 2 pieces in a 1-frame word -> 'dog' spills one frame later.
    assert starts == [2, 4, 6]
    ids = alignment.token_ids
    assert ids[1] == 0 and ids[3] == 0  # EPAD before 'hi' and before 'big'
    assert ids[2] == 10 and ids[4:6] == (11, 12) and ids[6] == 13


def test_frame_placement_rounds_half_frames_like_python_round():
    config = TextAlignmentConfig(collision_policy="frame_placement")
    # 0.20 s / 0.08 = 2.5 -> Python round -> 2 (banker's), floor -> 2, half-up -> 3
    # 0.36 s / 0.08 = 4.5 -> round -> 4 ; 0.44/0.08 = 5.5 -> 6
    spans = [_Span(0.20, 0.30, "a"), _Span(0.36, 0.40, "b"), _Span(0.44, 0.6, "c")]
    alignment = align_sentencepiece_words(_WordTokenizer(), "a b c", spans, 12, config=config)
    assert [w.frame_start for w in alignment.words] == [2, 4, 6]
    assert round(0.44 / 0.08) == 6 and int(0.44 * 12.5) == 5


# ------------------------------------------------------------------ stage audio from row repos
def test_stage_audio_downloads_from_the_repos_named_in_rows(tmp_path):
    manifest = tmp_path / "pairs.jsonl"
    _write_jsonl(manifest, [{
        "id": "r0",
        "part_a": {"repo": "team2-2-59/sarvam-midterm-dataset", "revision": "h", "audio": "src/a.wav"},
        "part_b": {"repo": "samplergugu/sarvam-checkpoint-ft-pairs", "revision": "e", "file_name": "en/a.wav"},
    }])
    calls = []

    def fake_download(**kwargs):
        calls.append((kwargs["repo_id"], kwargs["filename"], kwargs["revision"]))
        target = Path(kwargs["local_dir"]) / kwargs["filename"]
        target.parent.mkdir(parents=True, exist_ok=True)
        sf.write(target, np.zeros(1920, np.float32), 24000, subtype="PCM_16")
        return str(target)

    report = stage_selected_audio(
        manifest_path=manifest, part_a_root=tmp_path / "a", part_b_root=tmp_path / "b",
        report_path=tmp_path / "report.json", hindi_token="t1", english_token="t2",
        workers=1, downloader=fake_download,
    )
    assert ("samplergugu/sarvam-checkpoint-ft-pairs", "en/a.wav", "e") in calls
    assert ("team2-2-59/sarvam-midterm-dataset", "src/a.wav", "h") in calls
    assert report["target_dataset"]["repo_id"] == "samplergugu/sarvam-checkpoint-ft-pairs"


def _plan_fixture(tmp_path, count=1):
    from test_trainer import _fixture

    config, loaded, mimi, _ = _fixture(tmp_path)
    manifest = tmp_path / "pairs.jsonl"
    base = json.loads(manifest.read_text(encoding="utf-8").splitlines()[0])
    rows = []
    for index in range(count):
        row = json.loads(json.dumps(base))
        row["pair"]["id"] = f"pair-{index + 1}"
        # original word at 0.08 s, plan adds 2 head frames -> 0.24 s on the padded clock
        row["target"]["words"] = [{"word": "hi", "start": 0.24, "end": 0.32}]
        row["plan"] = {"head_frames": 2, "insertions": [], "head_s": 0.16,
                       "policy": {"mode": "splice", "lookahead": 1, "margin": 0.24}}
        rows.append(json.dumps(row))
    manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    config["data"]["field_map"]["target_plan"] = "plan"
    config["data"]["text_alignment"] = {"collision_policy": "frame_placement"}
    return config, loaded, mimi


def test_prepare_encodes_the_padded_english_and_trains(tmp_path, monkeypatch):
    from sarvam_lora_sft import token_cache
    from sarvam_lora_sft.trainer import prepare_tokens, train

    config, loaded, mimi = _plan_fixture(tmp_path)
    result = prepare_tokens(config, loaded=loaded)
    assert result["written"] == 1 and result["skipped_pairs"] == 0
    target_input = mimi.inputs[0].reshape(-1)
    # fixture target WAV = 3 frames; plan adds 2 head frames of silence before Mimi
    assert target_input.shape[0] == 5 * 1920
    assert torch.all(target_input[: 2 * 1920] == 0)
    monkeypatch.setattr("sarvam_lora_sft.trainer._save", lambda *a, **k: None)
    out = train(config, loaded=loaded, max_steps=1)
    assert out["global_step"] == 1


def test_unplaceable_pair_is_skipped_and_left_out_of_training(tmp_path, monkeypatch):
    from sarvam_lora_sft import trainer
    from sarvam_lora_sft.text_alignment import TextAlignmentError

    config, loaded, _ = _plan_fixture(tmp_path, count=2)
    real_save = trainer._save_pair_cache

    def flaky(pair, *args, **kwargs):
        if pair.pair_id == "pair-2":
            raise TextAlignmentError("word needs frames past target length")
        return real_save(pair, *args, **kwargs)

    monkeypatch.setattr(trainer, "_save_pair_cache", flaky)
    result = trainer.prepare_tokens(config, loaded=loaded)
    assert result["skipped_pairs"] == 1
    skipped = json.loads(Path(result["skipped_pairs_file"]).read_text())
    assert list(skipped) == ["pair-2"]
    monkeypatch.setattr(trainer, "_save", lambda *a, **k: None)
    out = trainer.train(config, loaded=loaded, max_steps=1)
    metadata = json.loads((tmp_path / "run" / "run_metadata.json").read_text())
    assert metadata["skipped_pairs"]["train"] == ["pair-2"]
    steps = [json.loads(l) for l in (tmp_path / "run" / "logs" / "train.jsonl").read_text().splitlines()]
    assert all("pair-2" not in s["pair_ids"] for s in steps)
