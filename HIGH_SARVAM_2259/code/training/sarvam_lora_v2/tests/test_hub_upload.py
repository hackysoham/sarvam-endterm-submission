import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from sarvam_lora_sft import hub_upload


class _MockHfApi:
    def __init__(self, *, private=True):
        self.private = private
        self.files = []
        self.repo_info_calls = []
        self.list_repo_files_calls = []
        self.upload_calls = []
        self.upload_contents = {}

    def repo_info(self, **kwargs):
        self.repo_info_calls.append(kwargs)
        return SimpleNamespace(private=self.private)

    def upload_folder(self, **kwargs):
        self.upload_calls.append(kwargs)
        folder = Path(kwargs["folder_path"])
        self.upload_contents = {
            item.relative_to(folder).as_posix(): item.read_bytes()
            for item in folder.rglob("*")
            if item.is_file()
        }

    def list_repo_files(self, **kwargs):
        self.list_repo_files_calls.append(kwargs)
        return list(self.files)


def _checkpoint(tmp_path, step=12):
    root = tmp_path / f"step_{step:08d}"
    root.mkdir()
    (root / "adapter.safetensors").write_bytes(b"adapter")
    (root / "resolved_config.json").write_text("{}", encoding="utf-8")
    (root / "metadata.json").write_text(
        json.dumps({"global_step": step}), encoding="utf-8"
    )
    # These local artifacts must not be included in the upload.
    (root / "training_state.pt").write_bytes(b"optimizer state")
    (root / "cache.bin").write_bytes(b"cached data")
    return root


def test_upload_uses_private_repo_and_only_allowlisted_files(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-token")
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
    api = _MockHfApi(private=True)

    result = hub_upload.upload_adapter_checkpoint(_checkpoint(tmp_path), api=api)

    assert api.repo_info_calls == [
        {
            "repo_id": "team2-2-59/sarvam_endterm_model",
            "repo_type": "model",
            "token": "test-token",
        }
    ]
    assert len(api.upload_calls) == 1
    upload = api.upload_calls[0]
    assert upload["repo_id"] == "team2-2-59/sarvam_endterm_model"
    assert upload["path_in_repo"] == (
        "lora_adapters/sarvam_global_lora_r32/step_00000012"
    )
    assert upload["allow_patterns"] == [
        "adapter.safetensors",
        "adapter_config.json",
        "README.md",
    ]
    assert upload["folder_path"] != str(tmp_path / "step_00000012")
    assert upload["token"] == "test-token"
    assert result["uploaded_files"] == list(hub_upload.UPLOAD_FILES)
    assert api.list_repo_files_calls
    assert set(api.upload_contents) == set(hub_upload.UPLOAD_FILES)
    assert "metadata.json" not in api.upload_contents
    assert "training_state.pt" not in api.upload_contents
    assert "cache.bin" not in api.upload_contents


def test_upload_includes_only_the_explicit_training_artifact_allowlist(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HF_TOKEN", "test-token")
    api = _MockHfApi(private=True)
    artifact_root = tmp_path / "local-artifacts"
    artifact_root.mkdir()
    artifacts = {}
    for name in hub_upload.TRAINING_ARTIFACT_FILES:
        path = artifact_root / name
        if name == "run_metadata.json":
            path.write_text(
                json.dumps(
                    {
                        "model": {
                            "asset_paths": {
                                "base_checkpoint": "/private/path/model.safetensors"
                            }
                        },
                        "data": {"pair_audio_sha256": {"pair-1": {"source": "abc"}}},
                    }
                ),
                encoding="utf-8",
            )
        else:
            path.write_text(f"safe artifact: {name}\n", encoding="utf-8")
        artifacts[name] = path

    result = hub_upload.upload_adapter_checkpoint(
        _checkpoint(tmp_path),
        training_artifacts=artifacts,
        api=api,
    )

    expected = set(hub_upload.ADAPTER_UPLOAD_FILES) | {
        f"training_artifacts/{name}"
        for name in hub_upload.TRAINING_ARTIFACT_FILES
    }
    assert set(api.upload_contents) == expected
    assert set(result["uploaded_files"]) == expected
    assert result["training_artifacts_uploaded"] is True
    exported_metadata = json.loads(
        api.upload_contents["training_artifacts/run_metadata.json"]
    )
    assert exported_metadata["model"]["asset_paths"]["base_checkpoint"] == (
        "model.safetensors"
    )
    assert exported_metadata["export_sanitization"]["credentials"] == "not_included"
    assert b"/private/path" not in api.upload_contents[
        "training_artifacts/run_metadata.json"
    ]
    assert "training_state.pt" not in api.upload_contents


def test_upload_refuses_missing_training_artifacts_before_hub_api(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-token")
    api = _MockHfApi(private=True)
    incomplete = {"training_run.jsonl": tmp_path / "training_run.jsonl"}
    incomplete["training_run.jsonl"].write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="exactly match the upload allowlist"):
        hub_upload.upload_adapter_checkpoint(
            _checkpoint(tmp_path), training_artifacts=incomplete, api=api
        )

    assert api.repo_info_calls == []
    assert api.upload_calls == []


def test_upload_accepts_configured_private_destination(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-token")
    api = _MockHfApi(private=True)
    result = hub_upload.upload_adapter_checkpoint(
        _checkpoint(tmp_path),
        repo_id="owner/custom-private-repo",
        adapter_directory="custom/adapters",
        api=api,
    )

    assert api.repo_info_calls[0]["repo_id"] == "owner/custom-private-repo"
    assert api.upload_calls[0]["repo_id"] == "owner/custom-private-repo"
    assert api.upload_calls[0]["path_in_repo"] == "custom/adapters/step_00000012"
    assert result["repo_id"] == "owner/custom-private-repo"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"repo_id": ""},
        {"adapter_directory": ""},
        {"adapter_directory": "../unsafe"},
        {"adapter_directory": "/absolute/path"},
        {"adapter_directory": "bad\\path"},
    ],
)
def test_upload_rejects_invalid_destination_before_api(tmp_path, monkeypatch, kwargs):
    monkeypatch.setenv("HF_TOKEN", "test-token")
    api = _MockHfApi(private=True)

    with pytest.raises(ValueError, match="repo_id|adapter_directory"):
        hub_upload.upload_adapter_checkpoint(_checkpoint(tmp_path), api=api, **kwargs)

    assert api.repo_info_calls == []
    assert api.upload_calls == []


@pytest.mark.parametrize("visibility", [False, None])
def test_upload_fails_closed_unless_repo_is_confirmed_private(
    tmp_path, monkeypatch, visibility
):
    monkeypatch.setenv("HUGGINGFACE_HUB_TOKEN", "test-token")
    api = _MockHfApi(private=visibility)

    with pytest.raises(PermissionError, match="not confirmed private"):
        hub_upload.upload_adapter_checkpoint(_checkpoint(tmp_path), api=api)

    assert api.repo_info_calls
    assert api.upload_calls == []


def test_upload_requires_standard_environment_token(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    api = _MockHfApi(private=True)

    with pytest.raises(ValueError, match="HF_TOKEN.*HUGGINGFACE_HUB_TOKEN"):
        hub_upload.upload_adapter_checkpoint(_checkpoint(tmp_path), api=api)

    assert api.repo_info_calls == []
    assert api.upload_calls == []


def test_upload_uses_runbook_token_file_when_environment_is_unset(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    token_file = tmp_path / ".hf_token"
    token_file.write_text("runbook-token\n", encoding="utf-8")
    if os.name == "posix":
        token_file.chmod(0o600)
    api = _MockHfApi(private=True)

    hub_upload.upload_adapter_checkpoint(_checkpoint(tmp_path), api=api)

    assert api.repo_info_calls[0]["token"] == "runbook-token"
    assert api.upload_calls[0]["token"] == "runbook-token"


@pytest.mark.skipif(os.name != "posix", reason="POSIX token file modes only")
def test_upload_refuses_group_or_world_readable_token_file(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    token_file = tmp_path / ".hf_token"
    token_file.write_text("runbook-token\n", encoding="utf-8")
    token_file.chmod(0o644)
    api = _MockHfApi(private=True)

    with pytest.raises(PermissionError, match="permissions"):
        hub_upload.upload_adapter_checkpoint(_checkpoint(tmp_path), api=api)

    assert api.repo_info_calls == []
    assert api.upload_calls == []


def test_upload_rejects_mismatched_checkpoint_step(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-token")
    api = _MockHfApi(private=True)
    checkpoint = _checkpoint(tmp_path, step=12)
    (checkpoint / "metadata.json").write_text(
        json.dumps({"global_step": 13}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="does not match metadata step"):
        hub_upload.upload_adapter_checkpoint(checkpoint, api=api)

    assert api.repo_info_calls == []
    assert api.upload_calls == []


def test_upload_refuses_to_overwrite_remote_step_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-token")
    api = _MockHfApi(private=True)
    api.files = [
        "lora_adapters/sarvam_global_lora_r32/step_00000012/adapter.safetensors"
    ]

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        hub_upload.upload_adapter_checkpoint(_checkpoint(tmp_path), api=api)

    assert api.upload_calls == []


def test_cli_rejects_push_during_dry_run(capsys):
    from sarvam_lora_sft.cli import main

    assert (
        main(
            [
                "train",
                "--config",
                "unused.yaml",
                "--dry-run",
                "--push-to-hub",
            ]
        )
        == 2
    )
    assert "--push-to-hub cannot be used with --dry-run" in capsys.readouterr().err
