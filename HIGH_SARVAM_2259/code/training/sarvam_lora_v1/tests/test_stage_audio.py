import json
from pathlib import Path

import pytest

from sarvam_lora_sft.stage_audio import (
    AudioStagingError,
    stage_selected_audio,
)


def write_manifest(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def pair_row(pair_id="pair-1", source_audio="source_audio/one.wav"):
    return {
        "id": pair_id,
        "part_a": {
            "revision": "a" * 40,
            "audio": source_audio,
        },
        "part_b": {
            "revision": "b" * 40,
            "file_name": f"english_target_audio_silence_corrected/{pair_id}.wav",
        },
    }


def test_stage_downloads_only_selected_audio_with_pinned_revisions(tmp_path):
    manifest = tmp_path / "pairs.jsonl"
    write_manifest(manifest, [pair_row(), pair_row("pair-2")])
    calls = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        destination = Path(kwargs["local_dir"]) / kwargs["filename"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"synthetic wave placeholder")
        return str(destination)

    report_path = tmp_path / "logs" / "audio-stage.json"
    report = stage_selected_audio(
        manifest_path=manifest,
        part_a_root=tmp_path / "part-a",
        part_b_root=tmp_path / "part-b",
        report_path=report_path,
        hindi_token="secret-hindi",
        english_token="secret-english",
        downloader=fake_download,
    )

    assert len(calls) == 3  # one shared source plus two distinct targets
    assert report["selected_pairs"] == 2
    assert report["unique_audio_files_requested"] == 3
    assert report["unique_audio_files_completed"] == 3
    assert report["failures"] == []
    assert report["credentials_logged_or_saved"] is False
    assert {call["revision"] for call in calls} == {"a" * 40, "b" * 40}
    saved_report = report_path.read_text(encoding="utf-8")
    assert "secret-hindi" not in saved_report
    assert "secret-english" not in saved_report


def test_stage_rejects_parent_traversal_before_downloading(tmp_path):
    manifest = tmp_path / "pairs.jsonl"
    write_manifest(manifest, [pair_row(source_audio="../outside.wav")])
    called = False

    def fake_download(**kwargs):
        nonlocal called
        called = True
        raise AssertionError("downloader must not run")

    with pytest.raises(AudioStagingError, match="safe repo-relative path"):
        stage_selected_audio(
            manifest_path=manifest,
            part_a_root=tmp_path / "part-a",
            part_b_root=tmp_path / "part-b",
            report_path=tmp_path / "logs" / "report.json",
            hindi_token="hindi",
            english_token="english",
            downloader=fake_download,
        )
    assert not called


def test_stage_report_sanitizes_hub_failures(tmp_path):
    manifest = tmp_path / "pairs.jsonl"
    write_manifest(manifest, [pair_row()])

    class FakeResponse:
        status_code = 401

    class FakeHubError(RuntimeError):
        response = FakeResponse()

    def failing_download(**kwargs):
        raise FakeHubError("contains secret-english")

    report_path = tmp_path / "logs" / "report.json"
    report = stage_selected_audio(
        manifest_path=manifest,
        part_a_root=tmp_path / "part-a",
        part_b_root=tmp_path / "part-b",
        report_path=report_path,
        hindi_token="secret-hindi",
        english_token="secret-english",
        downloader=failing_download,
        workers=1,
    )

    assert report["unique_audio_files_completed"] == 0
    assert len(report["failures"]) == 2
    saved_report = report_path.read_text(encoding="utf-8")
    assert "secret" not in saved_report
    assert all(failure["http_status"] == 401 for failure in report["failures"])
