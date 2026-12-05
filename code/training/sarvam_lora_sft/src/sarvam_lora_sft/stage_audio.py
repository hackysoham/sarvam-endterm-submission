"""Download only the WAV files referenced by a selected training manifest."""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable, Mapping, Sequence

from huggingface_hub import hf_hub_download

from .pair_selection import ENGLISH_REPO_ID, HINDI_REPO_ID


class AudioStagingError(ValueError):
    """The selected-pair manifest is unsafe or cannot be staged."""


def stage_selected_audio(
    *,
    manifest_path: str | Path,
    part_a_root: str | Path,
    part_b_root: str | Path,
    report_path: str | Path,
    hindi_token: str,
    english_token: str,
    workers: int = 4,
    downloader: Callable[..., str] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Fetch unique source/target WAVs at the revisions embedded in the manifest.

    Tokens are only passed to the Hub client in memory. The returned report
    records filenames and sanitized error types/status codes, never token data
    or exception messages that might contain request details.
    """

    if not hindi_token.strip() or not english_token.strip():
        raise AudioStagingError("both Hindi and English read tokens are required")
    if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= 16:
        raise AudioStagingError("workers must be an integer from 1 to 16")

    manifest = Path(manifest_path).expanduser().resolve()
    source_root = Path(part_a_root).expanduser().resolve()
    target_root = Path(part_b_root).expanduser().resolve()
    report = Path(report_path).expanduser().resolve()
    if not manifest.is_file():
        raise FileNotFoundError(f"selected-pair manifest not found: {manifest}")
    if source_root == target_root:
        raise AudioStagingError("Part-A and Part-B audio roots must be different")
    if report in {manifest, source_root, target_root}:
        raise AudioStagingError("report path must not overwrite the manifest or an audio root")

    pair_ids: set[str] = set()
    source_revisions: set[str] = set()
    target_revisions: set[str] = set()
    source_repos: set[str] = set()
    target_repos: set[str] = set()
    tasks: dict[tuple[str, str, str], dict[str, Any]] = {}
    with manifest.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AudioStagingError(
                    f"{manifest}:{line_number}: invalid JSON"
                ) from exc
            if not isinstance(row, Mapping):
                raise AudioStagingError(
                    f"{manifest}:{line_number}: row must be a JSON object"
                )
            pair_id = row.get("id")
            part_a = row.get("part_a")
            part_b = row.get("part_b")
            if not isinstance(pair_id, str) or not pair_id.strip():
                raise AudioStagingError(
                    f"{manifest}:{line_number}: row has no nonempty id"
                )
            if pair_id in pair_ids:
                raise AudioStagingError(
                    f"{manifest}:{line_number}: duplicate pair id {pair_id!r}"
                )
            pair_ids.add(pair_id)
            if not isinstance(part_a, Mapping) or not isinstance(part_b, Mapping):
                raise AudioStagingError(
                    f"{manifest}:{line_number}: part_a/part_b objects are required"
                )
            source_revision = _required_string(
                part_a.get("revision"), manifest, line_number, "part_a.revision"
            )
            target_revision = _required_string(
                part_b.get("revision"), manifest, line_number, "part_b.revision"
            )
            source_path = _safe_audio_path(
                part_a.get("audio"), manifest, line_number, "part_a.audio"
            )
            target_path = _safe_audio_path(
                part_b.get("file_name"), manifest, line_number, "part_b.file_name"
            )
            # Rows may name their repos (causal pair manifests do); else the
            # original Part-A / silence-corrected English defaults.
            source_repo = str(part_a.get("repo") or HINDI_REPO_ID)
            target_repo = str(part_b.get("repo") or ENGLISH_REPO_ID)
            source_repos.add(source_repo)
            target_repos.add(target_repo)
            source_revisions.add(source_revision)
            target_revisions.add(target_revision)
            _add_task(
                tasks,
                source_repo,
                source_revision,
                source_path,
                source_root,
                hindi_token,
                pair_id,
            )
            _add_task(
                tasks,
                target_repo,
                target_revision,
                target_path,
                target_root,
                english_token,
                pair_id,
            )

    if not pair_ids:
        raise AudioStagingError("selected-pair manifest contains no records")
    if len(source_revisions) != 1 or len(target_revisions) != 1:
        raise AudioStagingError(
            "manifest must use exactly one pinned revision for each audio dataset"
        )
    if len(source_repos) != 1 or len(target_repos) != 1:
        raise AudioStagingError("manifest must use exactly one repo for each audio dataset")

    if downloader is None:
        # Fail fast on a wrong token: a private repo answers 404 "Repository
        # Not Found" per file otherwise, and files already on disk hide it.
        from huggingface_hub import HfApi

        checks = (
            ("Hindi", next(iter(source_repos)), next(iter(source_revisions)), hindi_token),
            ("English", next(iter(target_repos)), next(iter(target_revisions)), english_token),
        )
        for label, repo_id, revision, token in checks:
            try:
                HfApi().dataset_info(repo_id, revision=revision, token=token)
            except Exception as exc:
                raise AudioStagingError(
                    f"the {label} token cannot read {repo_id}@{revision[:8]} "
                    f"({type(exc).__name__}); use a token with read access to that repo"
                ) from None
            print(f"{label} token OK for {repo_id}")

    source_root.mkdir(parents=True, exist_ok=True)
    target_root.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    fetch = downloader or hf_hub_download
    task_values = list(tasks.values())
    failures: list[dict[str, Any]] = []
    completed = 0

    def download(task: Mapping[str, Any]) -> tuple[Mapping[str, Any], str | None, Exception | None]:
        try:
            local_path = fetch(
                repo_id=task["repo_id"],
                filename=task["filename"],
                revision=task["revision"],
                repo_type="dataset",
                token=task["token"],
                local_dir=str(task["root"]),
            )
            if not Path(local_path).is_file():
                raise FileNotFoundError("Hub client returned no local file")
            return task, str(Path(local_path).resolve()), None
        except Exception as exc:  # sanitized before report or display
            return task, None, exc

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(download, task) for task in task_values]
        for future in as_completed(futures):
            task, local_path, error = future.result()
            completed += 1
            if progress is not None:
                progress(completed, len(task_values))
            if error is not None:
                response = getattr(error, "response", None)
                failures.append(
                    {
                        "repo_id": task["repo_id"],
                        "revision": task["revision"],
                        "filename": task["filename"],
                        "pair_ids": task["pair_ids"],
                        "error_type": type(error).__name__,
                        "http_status": getattr(response, "status_code", None),
                    }
                )

    report_data: dict[str, Any] = {
        "manifest": manifest.name,
        "manifest_sha256": _sha256_file(manifest),
        "selected_pairs": len(pair_ids),
        "unique_audio_files_requested": len(task_values),
        "unique_audio_files_completed": len(task_values) - len(failures),
        "source_dataset": {
            "repo_id": next(iter(source_repos)),
            "revision": next(iter(source_revisions)),
            "local_root": str(source_root),
        },
        "target_dataset": {
            "repo_id": next(iter(target_repos)),
            "revision": next(iter(target_revisions)),
            "local_root": str(target_root),
        },
        "failures": failures,
        "credentials_logged_or_saved": False,
    }
    _write_report(report, report_data)
    return report_data


def _add_task(
    tasks: dict[tuple[str, str, str], dict[str, Any]],
    repo_id: str,
    revision: str,
    filename: str,
    root: Path,
    token: str,
    pair_id: str,
) -> None:
    key = (repo_id, revision, filename)
    if key not in tasks:
        tasks[key] = {
            "repo_id": repo_id,
            "revision": revision,
            "filename": filename,
            "root": root,
            "token": token,
            "pair_ids": [],
        }
    tasks[key]["pair_ids"].append(pair_id)


def _required_string(value: Any, path: Path, line: int, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AudioStagingError(f"{path}:{line}: {field} must be nonempty text")
    return value.strip()


def _safe_audio_path(value: Any, path: Path, line: int, field: str) -> str:
    filename = _required_string(value, path, line, field)
    posix_path = PurePosixPath(filename.replace("\\", "/"))
    windows_path = PureWindowsPath(filename)
    if (
        not posix_path.parts
        or posix_path.as_posix() in {"", "."}
        or posix_path.is_absolute()
        or windows_path.is_absolute()
        or windows_path.drive
        or any(part in {"", ".", ".."} for part in posix_path.parts)
    ):
        raise AudioStagingError(f"{path}:{line}: {field} must be a safe repo-relative path")
    return posix_path.as_posix()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_report(path: Path, report: Mapping[str, Any]) -> None:
    payload = (json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as stream:
            stream.write(payload)
            temporary_path = Path(stream.name)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _read_token_file(path: str | Path) -> str:
    token_path = Path(path).expanduser()
    if not token_path.is_file():
        raise FileNotFoundError(f"token file not found: {token_path}")
    token = token_path.read_text(encoding="utf-8").strip()
    if token.lower().startswith("bearer "):
        token = token[7:].strip()
    if not token or any(character.isspace() for character in token):
        raise AudioStagingError(f"token file is empty or malformed: {token_path}")
    return token


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sarvam-lora-stage-audio",
        description="Download only the WAV files listed in the selected-pair manifest.",
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--part-a-root", required=True)
    parser.add_argument("--part-b-root", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--hindi-token-file",
        help="optional protected file; otherwise prompt without echoing the token",
    )
    parser.add_argument(
        "--english-token-file",
        help="optional protected file; otherwise prompt without echoing the token",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        hindi_token = (
            _read_token_file(args.hindi_token_file)
            if args.hindi_token_file
            else getpass.getpass("Hindi dataset read token (hidden): ")
        )
        english_token = (
            _read_token_file(args.english_token_file)
            if args.english_token_file
            else getpass.getpass("English dataset read token (hidden): ")
        )

        def print_progress(done: int, total: int) -> None:
            if done % 100 == 0 or done == total:
                print(f"Audio files staged: {done}/{total}")

        report = stage_selected_audio(
            manifest_path=args.manifest,
            part_a_root=args.part_a_root,
            part_b_root=args.part_b_root,
            report_path=args.report,
            hindi_token=hindi_token,
            english_token=english_token,
            workers=args.workers,
            progress=print_progress,
        )
    except (AudioStagingError, OSError, TypeError, ValueError) as exc:
        print(f"error: {exc}")
        return 2
    finally:
        # Drop references promptly; token values are never written to disk.
        if "hindi_token" in locals():
            del hindi_token
        if "english_token" in locals():
            del english_token

    print(
        json.dumps(
            {
                "report": str(Path(args.report).expanduser()),
                "selected_pairs": report["selected_pairs"],
                "audio_requested": report["unique_audio_files_requested"],
                "audio_completed": report["unique_audio_files_completed"],
                "failures": len(report["failures"]),
                "credentials_logged_or_saved": False,
            },
            indent=2,
        )
    )
    return 0 if not report["failures"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
