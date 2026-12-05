"""Unit tests for synthesis engine, retry mechanisms, attempt logs, and resumption."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from conftest import FakeASR, FakeSynth
from meeseks.config import Config
from meeseks.schema import read_jsonl, validate_manifest
from meeseks.synth import parse_shard, run_synthesis, stable_seed


def test_stable_seed():
    s1 = stable_seed(0, "S1", "v1", 0)
    s2 = stable_seed(0, "S1", "v1", 0)
    s3 = stable_seed(0, "S1", "v1", 1)
    assert s1 == s2
    assert s1 != s3
    assert 0 <= s1 < 2**31


def test_parse_shard():
    assert parse_shard(None) is None
    assert parse_shard("1/4") == (1, 4)
    assert parse_shard("3/4") == (3, 4)
    with pytest.raises(ValueError):
        parse_shard("5/4")
    with pytest.raises(ValueError):
        parse_shard("invalid")


def test_retry_keeps_a_good_clip_and_manifest_is_valid(tmp_path: Path, synth: FakeSynth, refs, sentences):
    cfg = Config(max_attempts=3, save_rejected=True)
    asr = FakeASR(synth, garble_first=[sentences[0].text])  # S1 fails once, then passes
    stats = run_synthesis(cfg, sentences, refs, synth, asr, tmp_path, progress=None)
    assert stats["kept"] == 4
    assert stats["failed"] == 0
    assert stats["attempts"] == 5  # S1 needed 2 attempts

    attempts = read_jsonl(tmp_path / "attempts.jsonl")
    s1_attempts = [a for a in attempts if a["sentence_id"] == "S1"]
    assert len(s1_attempts) == 2
    assert [a["kept"] for a in s1_attempts] == [False, True]
    assert s1_attempts[0]["seed"] != s1_attempts[1]["seed"]

    assert len(list((tmp_path / "rejected").glob("*.wav"))) == 1
    res = validate_manifest(tmp_path / "synth_manifest.jsonl", tmp_path)
    assert res["issues"] == []
    assert res["records"] == 4

    rec = read_jsonl(tmp_path / "synth_manifest.jsonl")[0]
    assert rec["source"]["synthetic"] is True
    assert rec["pipeline"]["seed"] >= 0


def test_sentence_that_never_passes_is_recorded_as_failed_and_left_out(tmp_path: Path, synth: FakeSynth, refs, sentences):
    cfg = Config(max_attempts=2)
    asr = FakeASR(synth, always_garble=[sentences[1].text])
    stats = run_synthesis(cfg, sentences, refs, synth, asr, tmp_path, progress=None)
    assert stats["kept"] == 3
    assert stats["failed"] == 1
    assert read_jsonl(tmp_path / "failed.jsonl")[0]["sentence_id"] == "S2"
    assert all(r["id"] != "rec-S2-lah002_1" for r in read_jsonl(tmp_path / "synth_manifest.jsonl"))


def test_resume_skips_finished_pairs(tmp_path: Path, synth: FakeSynth, refs, sentences):
    cfg = Config()
    run_synthesis(cfg, sentences[:2], refs, synth, FakeASR(synth), tmp_path, progress=None)
    n_calls = len(synth.calls)
    stats = run_synthesis(cfg, sentences, refs, synth, FakeASR(synth), tmp_path, progress=None)
    assert stats["skipped"] == 2
    assert stats["kept"] == 2
    assert len(synth.calls) == n_calls + 2
    assert len(read_jsonl(tmp_path / "synth_manifest.jsonl")) == 4


def test_precache_prompts_is_called_for_voice_references(tmp_path: Path, synth: FakeSynth, refs, sentences):
    cfg = Config()
    run_synthesis(cfg, sentences, refs, synth, FakeASR(synth), tmp_path, progress=None)
    # Ensure precache_prompts was called upfront
    assert len(synth.precached) > 0
    assert all(r in [ref.id for ref in refs] for r in synth.precached)


def test_wavlm_speaker_similarity_singleton():
    from meeseks.quality.speaker import check_speaker_similarity
    # When threshold is None, fast-path returns immediately without instantiating models
    ok, score = check_speaker_similarity(np.zeros(24000), np.zeros(24000), sr=24000, threshold=None)
    assert ok is True
    assert score == 1.0


def test_keep_rule_guards_against_nan():
    from meeseks.quality.keep_rule import decide
    # NaN CER should never pass
    check_nan = {"cer": float("nan"), "keys_total": 0, "all_keys": True, "missed": []}
    keep, reason = decide(check_nan)
    assert keep is False
    assert "NaN" in reason
