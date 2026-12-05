from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.pipeline import _format_duration, run
from src.schema import Alignment, ClipResult, SentenceOut, SourceMetadata, Transcript, WordSpan, WordOut


def test_format_duration():
    assert _format_duration(0) == "00m 00s"
    assert _format_duration(45) == "00m 45s"
    assert _format_duration(65) == "01m 05s"
    assert _format_duration(3665) == "1h 01m 05s"
    assert _format_duration(72000) == "20h 00m 00s"


def test_shard_partitioning_disjoint_and_complete(tmp_path: Path):
    # Create 10 dummy audio clips
    for i in range(10):
        (tmp_path / f"clip_{i:02d}.wav").write_bytes(b"dummy")

    all_clips = sorted(tmp_path.glob("*.wav"))
    num_shards = 3

    shard_0 = all_clips[0::num_shards]
    shard_1 = all_clips[1::num_shards]
    shard_2 = all_clips[2::num_shards]

    # Check partition sizes
    assert len(shard_0) == 4
    assert len(shard_1) == 3
    assert len(shard_2) == 3

    # Check disjoint
    assert set(shard_0).isdisjoint(set(shard_1))
    assert set(shard_1).isdisjoint(set(shard_2))
    assert set(shard_0).isdisjoint(set(shard_2))

    # Check union covers all clips exactly
    assert sorted(shard_0 + shard_1 + shard_2) == all_clips


def test_invalid_shard_parameters(tmp_path: Path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    (in_dir / "test.wav").write_bytes(b"dummy")

    with pytest.raises(ValueError, match="num_shards must be >= 1"):
        run(
            input_dir=in_dir,
            output_dir=out_dir,
            asr_name="dummy",
            asr_params={},
            aligner_name="dummy",
            aligner_params={},
            num_shards=0,
            shard_id=0,
        )

    with pytest.raises(ValueError, match="is out of bounds"):
        run(
            input_dir=in_dir,
            output_dir=out_dir,
            asr_name="dummy",
            asr_params={},
            aligner_name="dummy",
            aligner_params={},
            num_shards=4,
            shard_id=4,
        )


def test_fault_tolerance_continues_on_corrupt_clip(tmp_path: Path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()

    # Create 3 clips: clip_0 (good), clip_1 (bad/corrupt), clip_2 (good)
    (in_dir / "clip_0.wav").write_bytes(b"good0")
    (in_dir / "clip_1.wav").write_bytes(b"corrupt")
    (in_dir / "clip_2.wav").write_bytes(b"good2")

    def mock_preprocess(src: Path, dst: Path):
        if "clip_1" in src.name:
            raise ValueError("Corrupt audio header in clip_1")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"wav")
        return dst

    mock_asr = MagicMock()
    mock_asr.transcribe.return_value = Transcript(text="परीक्षण")

    mock_aligner = MagicMock()
    mock_aligner.align.return_value = Alignment(
        start=0.0,
        end=1.0,
        words=[WordSpan(word="परीक्षण", start=0.0, end=1.0)],
    )

    mock_punct = MagicMock()
    mock_punct.punctuate.return_value = "परीक्षण।"

    with patch("src.pipeline.preprocess", side_effect=mock_preprocess), \
         patch("src.pipeline.get_duration", return_value=1.0), \
         patch("src.pipeline.get_asr", return_value=mock_asr), \
         patch("src.pipeline.get_aligner", return_value=mock_aligner), \
         patch("src.pipeline.get_punctuation", return_value=mock_punct):

        run(
            input_dir=in_dir,
            output_dir=out_dir,
            asr_name="dummy_asr",
            asr_params={},
            aligner_name="dummy_aligner",
            aligner_params={},
            punct_name="dummy_punct",
            punct_params={},
        )

    # clip_0 and clip_2 should have valid JSON outputs
    assert (out_dir / "clip_0.json").exists()
    assert (out_dir / "clip_2.json").exists()
    assert not (out_dir / "clip_1.json").exists()

    # failed_clips.log should record the corrupt clip
    failed_log = out_dir / "failed_clips.log"
    assert failed_log.exists()
    log_content = failed_log.read_text(encoding="utf-8")
    assert "clip_1.wav" in log_content
    assert "Corrupt audio header in clip_1" in log_content


def test_skip_logic_avoids_audio_preprocessing_on_enrichment(tmp_path: Path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()

    clip = in_dir / "clip_exist.wav"
    clip.write_bytes(b"dummy")

    # Create existing JSON that only needs punctuation
    existing_data = ClipResult(
        id="clip_exist",
        audio="clip_exist.wav",
        duration=2.0,
        source=SourceMetadata(corpus="test", source_file="clip_exist.wav", start=0.0, end=2.0, synthetic=False),
        sentences=[
            SentenceOut(
                hi_text="परीक्षण वाक्य",
                hi_start=0.0,
                hi_end=2.0,
            )
        ],
        hi_words=[WordOut(w="परीक्षण", start=0.0, end=1.0), WordOut(w="वाक्य", start=1.0, end=2.0)],
    )
    (out_dir / "clip_exist.json").write_text(existing_data.model_dump_json(indent=2), encoding="utf-8")

    preprocess_mock = MagicMock()
    mock_punct = MagicMock()
    mock_punct.punctuate.return_value = "परीक्षण वाक्य।"

    with patch("src.pipeline.preprocess", preprocess_mock), \
         patch("src.pipeline.get_punctuation", return_value=mock_punct):

        run(
            input_dir=in_dir,
            output_dir=out_dir,
            asr_name="dummy_asr",
            asr_params={},
            aligner_name="dummy_aligner",
            aligner_params={},
            punct_name="dummy_punct",
            punct_params={},
        )

    # preprocess must NOT be called on enrichment
    assert preprocess_mock.call_count == 0
    updated_res = ClipResult.model_validate_json((out_dir / "clip_exist.json").read_text(encoding="utf-8"))
    assert updated_res.sentences[0].hi_text == "परीक्षण वाक्य।"


def test_empty_speech_silent_clip_handled_and_skipped(tmp_path: Path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()

    clip = in_dir / "silent.wav"
    clip.write_bytes(b"dummy")

    mock_asr = MagicMock()
    mock_asr.transcribe.return_value = Transcript(text="")

    mock_aligner = MagicMock()
    mock_aligner.align.return_value = Alignment(start=0.0, end=1.0, words=[])

    mock_punct = MagicMock()
    mock_punct.punctuate.return_value = ""

    with patch("src.pipeline.preprocess", return_value=clip), \
         patch("src.pipeline.get_duration", return_value=1.0), \
         patch("src.pipeline.get_asr", return_value=mock_asr), \
         patch("src.pipeline.get_aligner", return_value=mock_aligner), \
         patch("src.pipeline.get_punctuation", return_value=mock_punct):

        # First run: process silent clip
        run(
            input_dir=in_dir,
            output_dir=out_dir,
            asr_name="dummy_asr",
            asr_params={},
            aligner_name="dummy_aligner",
            aligner_params={},
            punct_name="dummy_punct",
            punct_params={},
        )

        res_path = out_dir / "silent.json"
        assert res_path.exists()
        res1 = ClipResult.model_validate_json(res_path.read_text(encoding="utf-8"))
        assert res1.hi_words == []
        assert res1.sentences[0].hi_text == ""

        # Second run: must skip silent clip and NOT invoke ASR again
        mock_asr.transcribe.reset_mock()
        run(
            input_dir=in_dir,
            output_dir=out_dir,
            asr_name="dummy_asr",
            asr_params={},
            aligner_name="dummy_aligner",
            aligner_params={},
            punct_name="dummy_punct",
            punct_params={},
        )
        assert mock_asr.transcribe.call_count == 0


def test_empty_shard_zero_clips_handled_cleanly(tmp_path: Path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()

    (in_dir / "clip_0.wav").write_bytes(b"dummy")

    with patch("src.pipeline.get_punctuation"):
        # Shard 1 of 2 with only 1 clip total: shard 1 has 0 clips assigned
        run(
            input_dir=in_dir,
            output_dir=out_dir,
            asr_name="dummy_asr",
            asr_params={},
            aligner_name="dummy_aligner",
            aligner_params={},
            punct_name="dummy_punct",
            punct_params={},
            shard_id=1,
            num_shards=2,
        )


def test_staged_execution_phases(tmp_path: Path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()

    (in_dir / "sample_0.wav").write_bytes(b"dummy_audio_bytes")

    mock_asr = MagicMock()
    mock_asr.transcribe.return_value = Transcript(text="यह एक परीक्षण है")

    mock_aligner = MagicMock()
    mock_aligner.align.return_value = Alignment(
        start=0.0,
        end=2.0,
        words=[
            WordSpan(word="यह", start=0.0, end=0.4),
            WordSpan(word="एक", start=0.4, end=0.8),
            WordSpan(word="परीक्षण", start=0.8, end=1.5),
            WordSpan(word="है", start=1.5, end=2.0),
        ],
    )

    mock_punct = MagicMock()
    mock_punct.punctuate.return_value = "यह एक परीक्षण है।"

    mock_t2t = MagicMock()
    mock_t2t_res = MagicMock()
    mock_t2t_res.en_text = "This is a test."
    mock_t2t_res.en_alt = ["It is a test."]
    mock_t2t_res.translation_method = "indictrans2"
    mock_t2t.translate.return_value = mock_t2t_res

    with patch("src.pipeline.preprocess", return_value=in_dir / "sample_0.wav"), \
         patch("src.pipeline.get_duration", return_value=2.0), \
         patch("src.pipeline.get_asr", return_value=mock_asr), \
         patch("src.pipeline.get_aligner", return_value=mock_aligner), \
         patch("src.pipeline.get_punctuation", return_value=mock_punct), \
         patch("src.pipeline.get_t2t", return_value=mock_t2t):

        run(
            input_dir=in_dir,
            output_dir=out_dir,
            asr_name="dummy_asr",
            asr_params={},
            aligner_name="dummy_aligner",
            aligner_params={},
            punct_name="dummy_punct",
            punct_params={},
            t2t_name="dummy_t2t",
            t2t_params={},
            staged=True,
        )

    out_file = out_dir / "sample_0.json"
    assert out_file.exists()
    clip_res = ClipResult.model_validate_json(out_file.read_text(encoding="utf-8"))
    assert clip_res.id == "sample_0"
    assert clip_res.sentences[0].hi_text == "यह एक परीक्षण है।"
    assert len(clip_res.sentences) == 1
    assert clip_res.sentences[0].en_text == "This is a test."
    assert clip_res.sentences[0].en_alt == ["It is a test."]
    assert clip_res.translation_method == "indictrans2"

