"""Guarded upload of LoRA adapters and selected training artifacts to a private repo."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
from typing import Any, Mapping


TARGET_REPO = "team2-2-59/sarvam_endterm_model"
ADAPTER_DIRECTORY = "lora_adapters/sarvam_global_lora_r32"
ADAPTER_UPLOAD_FILES = (
    "adapter.safetensors",
    "adapter_config.json",
    "README.md",
)
# Required on every training upload (G2: logs + training-pair manifests).
#   training_run.jsonl  production log: final step records of this run
#   train.jsonl         append-only history (every step ever logged, incl. resumes)
TRAINING_ARTIFACT_FILES = (
    "training_pairs.jsonl",
    "training_pairs.part_a_reference.jsonl",
    "training_pairs.summary.json",
    "training_run.jsonl",
    "train.jsonl",
    "run_metadata.json",
    "training_summary.json",
)
# Uploaded when present (validation split + its loss log).
OPTIONAL_ARTIFACT_FILES = (
    "validation_pairs.jsonl",
    "validation_pairs.summary.json",
    "validation.jsonl",
)
# Kept as the adapter-only legacy allowlist for callers that do not request
# training artifacts. The training CLI passes the complete artifact mapping.
UPLOAD_FILES = ADAPTER_UPLOAD_FILES


def _resolve_token() -> str:
    for variable in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        if variable in os.environ:
            token = os.environ[variable].strip()
            if not token:
                raise ValueError(f"{variable} is set but empty after trimming whitespace")
            return token

    token_path = Path.home() / ".hf_token"
    if os.name == "posix":
        try:
            mode = token_path.stat().st_mode
        except FileNotFoundError:
            raise ValueError(
                "Hub upload requires HF_TOKEN, HUGGINGFACE_HUB_TOKEN, or $HOME/.hf_token"
            ) from None
        except OSError:
            raise ValueError("Cannot access the Hub token file at $HOME/.hf_token") from None
        if stat.S_IMODE(mode) & 0o077:
            raise PermissionError(
                "Refusing to read $HOME/.hf_token: POSIX permissions must not allow "
                "group or other access"
            )

    try:
        token = token_path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        raise ValueError(
            "Hub upload requires HF_TOKEN, HUGGINGFACE_HUB_TOKEN, or $HOME/.hf_token"
        ) from None
    except (OSError, UnicodeError):
        raise ValueError("Cannot read the Hub token file at $HOME/.hf_token") from None
    if not token:
        raise ValueError("$HOME/.hf_token is empty after trimming whitespace")
    return token


def upload_adapter_checkpoint(
    checkpoint_dir: str | Path,
    *,
    repo_id: str = TARGET_REPO,
    adapter_directory: str = ADAPTER_DIRECTORY,
    training_artifacts: Mapping[str, str | Path] | None = None,
    selection: Mapping[str, Any] | None = None,
    token: str | None = None,
    api: Any | None = None,
) -> dict[str, Any]:
    """Upload a LoRA adapter and, when supplied, selected training artifacts.

    The token is read from the standard Hugging Face environment variables or
    ``$HOME/.hf_token``; this function never loads dotenv files or creates or
    modifies the repository.
    ``training_artifacts`` must contain the complete fixed allowlist; arbitrary
    files, audio, optimizer state, and resolved local config are never uploaded.
    ``api`` is injectable for tests, while the token requirement remains active.
    """
    if not isinstance(repo_id, str) or not repo_id.strip():
        raise ValueError("Hub repo_id must be a non-empty repository ID")
    repo_id = repo_id.strip()
    if (
        not isinstance(adapter_directory, str)
        or not adapter_directory.strip()
        or "\\" in adapter_directory
        or adapter_directory.startswith("/")
        or any(part in {"", ".", ".."} for part in adapter_directory.split("/"))
    ):
        raise ValueError("Hub adapter_directory must be a safe relative POSIX path")
    adapter_directory = adapter_directory.strip("/")

    token = token or _resolve_token()

    root = Path(checkpoint_dir).expanduser()
    if not root.is_dir():
        raise ValueError(f"Checkpoint directory does not exist: {root}")

    metadata_path = root / "metadata.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read checkpoint metadata at {metadata_path}") from exc
    step = metadata.get("global_step")
    if isinstance(step, bool) or not isinstance(step, int) or step <= 0:
        raise ValueError(
            "Checkpoint metadata must contain a positive integer global_step"
        )
    expected_name = f"step_{step:08d}"
    if root.name != expected_name:
        raise ValueError(
            f"Checkpoint directory {root.name!r} does not match metadata step {expected_name!r}"
        )

    adapter_path = root / "adapter.safetensors"
    if not adapter_path.is_file():
        raise ValueError(f"Checkpoint is missing adapter weights: {adapter_path}")
    normalized_artifacts: dict[str, Path] | None = None
    if training_artifacts is not None:
        required = set(TRAINING_ARTIFACT_FILES)
        allowed = required | set(OPTIONAL_ARTIFACT_FILES)
        if not required <= set(training_artifacts) <= allowed:
            missing = sorted(required - set(training_artifacts))
            unexpected = sorted(set(training_artifacts) - allowed)
            raise ValueError(
                "Training artifact mapping must exactly match the upload allowlist; "
                f"missing={missing}, unexpected={unexpected}"
            )
        normalized_artifacts = {
            name: Path(training_artifacts[name]).expanduser()
            for name in (*TRAINING_ARTIFACT_FILES, *OPTIONAL_ARTIFACT_FILES)
            if name in training_artifacts
        }
        missing_files = [
            str(path) for path in normalized_artifacts.values() if not path.is_file()
        ]
        if missing_files:
            raise FileNotFoundError(
                "Refusing Hub upload because required training artifacts are missing: "
                + ", ".join(missing_files)
            )

    if api is None:
        try:
            from huggingface_hub import HfApi
        except ImportError as exc:
            raise RuntimeError(
                "huggingface_hub is required for --push-to-hub"
            ) from exc
        api = HfApi(token=token)

    # Fail closed if the repository cannot be confirmed private. In particular,
    # unknown/missing `private` metadata must never be treated as private.
    try:
        repo = api.repo_info(repo_id=repo_id, repo_type="model", token=token)
    except Exception:
        raise RuntimeError(
            f"Could not confirm that {repo_id} is private; refusing upload"
        ) from None
    if getattr(repo, "private", None) is not True:
        raise PermissionError(
            f"Refusing Hub upload: {repo_id} is not confirmed private"
        )

    destination = f"{adapter_directory}/{expected_name}"
    try:
        existing = api.list_repo_files(
            repo_id=repo_id,
            repo_type="model",
            token=token,
        )
    except Exception:
        raise RuntimeError(
            f"Could not check whether {destination} already exists; refusing upload"
        ) from None
    if any(
        name == destination or name.startswith(destination.rstrip("/") + "/")
        for name in existing
    ):
        raise FileExistsError(
            f"Refusing to overwrite existing Hub adapter directory: {destination}"
        )

    # The local resolved config is never copied. The optional run metadata is
    # sanitized to remove absolute local asset paths before export.
    try:
        resolved_config = json.loads(
            (root / "resolved_config.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        resolved_config = {}
    run_metadata = metadata.get("run_metadata", {})
    model_info = (
        run_metadata.get("model", {}) if isinstance(run_metadata, dict) else {}
    )
    assets = resolved_config.get("assets", {})
    lora = resolved_config.get("lora", {})
    inventory = run_metadata.get("trainable_inventory", {}) if isinstance(run_metadata, dict) else {}
    modules = inventory.get("modules", []) if isinstance(inventory, dict) else []
    adapter_config = {
        "format": "moshi_native_global_lora",
        "repo_id": repo_id,
        "base_checkpoint_repo": model_info.get("base_checkpoint_repo")
        or assets.get("base_checkpoint_repo"),
        "base_checkpoint_revision": model_info.get("base_checkpoint_revision")
        or assets.get("base_checkpoint_revision"),
        "support_assets_revision": assets.get("expected_support_assets_revision"),
        "global_step": step,
        "rank": lora.get("rank"),
        "scaling": lora.get("scaling"),
        "adapter_dtype": lora.get("trainable_dtype"),
        "target_modules": [
            item.get("name")
            for item in modules
            if isinstance(item, dict) and isinstance(item.get("name"), str)
        ],
        "adapter_only": True,
        # why this step was pushed (best validation loss, or final step)
        "checkpoint_selection": dict(selection) if selection else None,
        "training_artifacts": (
            [f"training_artifacts/{name}" for name in normalized_artifacts]
            if normalized_artifacts is not None
            else []
        ),
    }
    readme = (
        "# Sarvam Hibiki-Zero LoRA adapter\n\n"
        "This directory contains adapter weights only. It does not contain or "
        "replace the base checkpoint. Load the base checkpoint at the revision "
        "recorded in `adapter_config.json`, then attach these native Moshi LoRA "
        "weights with the pinned training/inference code.\n"
    )
    if normalized_artifacts is not None:
        readme += (
            "\n## Training artifacts\n\n"
            "The `training_artifacts/` subdirectory contains the selected "
            "training-pair JSONL and provenance, per-step metrics, and a "
            "pair-coverage summary. It contains no WAV audio, optimizer state, "
            "or base-model weights.\n"
        )
    with tempfile.TemporaryDirectory(prefix="sarvam-lora-hub-export-") as temp:
        export_dir = Path(temp)
        shutil.copyfile(adapter_path, export_dir / "adapter.safetensors")
        (export_dir / "adapter_config.json").write_text(
            json.dumps(adapter_config, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (export_dir / "README.md").write_text(readme, encoding="utf-8")
        upload_files = list(ADAPTER_UPLOAD_FILES)
        if normalized_artifacts is not None:
            artifacts_dir = export_dir / "training_artifacts"
            artifacts_dir.mkdir()
            for name, source_path in normalized_artifacts.items():
                destination_path = artifacts_dir / name
                if name == "run_metadata.json":
                    _write_sanitized_run_metadata(source_path, destination_path)
                else:
                    shutil.copyfile(source_path, destination_path)
                upload_files.append(f"training_artifacts/{name}")
        try:
            api.upload_folder(
                repo_id=repo_id,
                repo_type="model",
                token=token,
                folder_path=str(export_dir),
                path_in_repo=destination,
                allow_patterns=upload_files,
                commit_message=(
                    f"Upload LoRA adapter and training artifacts at step {step}"
                    if normalized_artifacts is not None
                    else f"Upload LoRA adapter checkpoint at step {step}"
                ),
            )
        except Exception:
            raise RuntimeError(
                "Hugging Face Hub upload failed; the local adapter checkpoint is preserved"
            ) from None

    return {
        "repo_id": repo_id,
        "path_in_repo": destination,
        "uploaded_files": (
            list(ADAPTER_UPLOAD_FILES)
            + (
                [f"training_artifacts/{name}" for name in normalized_artifacts]
                if normalized_artifacts is not None
                else []
            )
        ),
        "training_artifacts_uploaded": normalized_artifacts is not None,
        "global_step": step,
        "checkpoint_selection": dict(selection) if selection else None,
    }


def _write_sanitized_run_metadata(source: Path, destination: Path) -> None:
    try:
        metadata = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Cannot read run metadata for the private Hub export") from exc
    if not isinstance(metadata, dict):
        raise ValueError("Run metadata must be a JSON object")
    model = metadata.get("model")
    if isinstance(model, dict):
        asset_paths = model.get("asset_paths")
        if isinstance(asset_paths, dict):
            model["asset_paths"] = {
                key: Path(value).name if isinstance(value, str) else None
                for key, value in asset_paths.items()
            }
    metadata["export_sanitization"] = {
        "local_asset_paths": "filenames_only",
        "credentials": "not_included",
        "audio_files": "not_included",
    }
    destination.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def upload_evaluation_results(
    files: list[str | Path],
    *,
    repo_id: str,
    path_in_repo: str,
    token: str | None = None,
    api: Any | None = None,
) -> dict[str, Any]:
    """Upload the before/after JSON and both results tarballs (G2 scores) next to
    the adapter they belong to: ``<path_in_repo>/evaluation/``. Same private-repo
    guard as the adapter upload; the token never leaves the environment."""
    token = token or _resolve_token()
    paths = [Path(f).expanduser() for f in files if f]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing or not paths:
        raise FileNotFoundError("Refusing evaluation upload, missing: " + ", ".join(missing))
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
    try:
        repo = api.repo_info(repo_id=repo_id, repo_type="model", token=token)
    except Exception:
        raise RuntimeError(f"Could not confirm that {repo_id} is private; refusing upload") from None
    if getattr(repo, "private", None) is not True:
        raise PermissionError(f"Refusing Hub upload: {repo_id} is not confirmed private")
    destination = f"{path_in_repo.strip('/')}/evaluation"
    with tempfile.TemporaryDirectory(prefix="sarvam-lora-eval-export-") as temp:
        for path in paths:
            shutil.copyfile(path, Path(temp) / path.name)
        try:
            api.upload_folder(
                repo_id=repo_id,
                repo_type="model",
                token=token,
                folder_path=temp,
                path_in_repo=destination,
                allow_patterns=[p.name for p in paths],
                commit_message="Upload before/after evaluation results",
            )
        except Exception:
            raise RuntimeError("Evaluation upload failed; local results are preserved") from None
    return {"repo_id": repo_id, "path_in_repo": destination, "files": [p.name for p in paths]}
