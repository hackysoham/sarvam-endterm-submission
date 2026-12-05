"""Config-to-dataset adapters and byte-preserving WAV loading."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np
import soundfile as sf
import torch
from torch import Tensor

from .config import ConfigError
from .manifest import (
    FieldPaths,
    ManifestValidationReport,
    PairRecord,
    PathRoots,
    iter_pairs,
    validate_manifest,
)


def field_paths_from_config(data_config: Mapping[str, Any]) -> FieldPaths:
    """Build the schema adapter from configured dotted paths.

    Null optional fields are omitted. Missing required paths are reported before
    any examples are loaded; no physical manifest schema is guessed.
    """
    raw = data_config.get("field_map")
    if not isinstance(raw, Mapping):
        raise ConfigError("data.field_map must be a mapping of logical names to dotted paths")
    paths = {
        key: value
        for key, value in raw.items()
        if isinstance(value, str) and value.strip()
    }
    try:
        return FieldPaths.from_mapping(paths)
    except (TypeError, ValueError) as exc:
        raise ConfigError(
            "Complete data.field_map using the actual Part-B training-pair manifest; "
            f"adapter validation failed: {exc}"
        ) from exc


def path_roots_from_config(data_config: Mapping[str, Any]) -> PathRoots:
    """Resolve the independently configurable source and target audio roots."""
    roots = data_config.get("audio_roots", {})
    if not isinstance(roots, Mapping):
        raise ConfigError("data.audio_roots must be a mapping")
    return PathRoots(
        source_root=roots.get("source"),
        target_root=roots.get("target"),
    )


def sha256_file(path: str | Path) -> str:
    """Hash a file incrementally without loading it into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_manifest(path: str | Path) -> str:
    """Return the exact-byte SHA-256 of a manifest revision file."""
    return sha256_file(path)


def load_part_a_revision_index(
    manifest_path: str | Path, revision: str
) -> dict[str, str]:
    """Read only record IDs from the approved Part-A manifest for lineage checks."""
    if not isinstance(revision, str) or not revision.strip():
        raise ConfigError("data.part_a_revision must identify the frozen dataset commit")
    index: dict[str, str] = {}
    with Path(manifest_path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ConfigError(
                    f"Invalid Part-A JSONL at line {line_number}: {exc}"
                ) from exc
            record_id = record.get("id") if isinstance(record, dict) else None
            if not isinstance(record_id, str) or not record_id:
                raise ConfigError(
                    f"Part-A record at line {line_number} has no non-empty id"
                )
            if record_id in index:
                raise ConfigError(f"Duplicate Part-A record id {record_id!r}")
            index[record_id] = revision.strip()
    if not index:
        raise ConfigError(f"Part-A manifest contains no records: {manifest_path}")
    return index


def load_part_a_audio_index(
    manifest_path: str | Path,
    source_audio_root: str | Path | None,
) -> dict[str, Path]:
    """Resolve each approved Part-A record's original WAV path offline."""
    manifest = Path(manifest_path).expanduser().resolve()
    root = (
        Path(source_audio_root).expanduser().resolve()
        if source_audio_root is not None
        else manifest.parent
    )
    index: dict[str, Path] = {}
    with manifest.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ConfigError(
                    f"Invalid Part-A JSONL at line {line_number}: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise ConfigError(f"Part-A record at line {line_number} is not an object")
            record_id = record.get("id")
            audio = record.get("audio")
            if not isinstance(record_id, str) or not record_id:
                raise ConfigError(
                    f"Part-A record at line {line_number} has no non-empty id"
                )
            if not isinstance(audio, str) or not audio.strip():
                raise ConfigError(
                    f"Part-A record {record_id!r} has no relative audio path"
                )
            audio_path = Path(audio).expanduser()
            if not audio_path.is_absolute():
                audio_path = root / audio_path
            if record_id in index:
                raise ConfigError(f"Duplicate Part-A record id {record_id!r}")
            index[record_id] = audio_path.resolve()
    return index


def validate_training_manifest(
    config: Mapping[str, Any],
    *,
    check_audio: bool = True,
) -> tuple[ManifestValidationReport, dict[str, str]]:
    """Validate the configured pair manifest against the frozen Part-A revision."""
    data_config = config["data"]
    part_a_path = Path(data_config["part_a_manifest"]).expanduser()
    training_path = Path(data_config["training_manifest"]).expanduser()
    if not part_a_path.is_file():
        raise FileNotFoundError(f"Part-A manifest not found: {part_a_path}")
    if not training_path.is_file():
        raise FileNotFoundError(f"Training-pair manifest not found: {training_path}")

    revision = str(data_config.get("part_a_revision", "")).strip()
    part_a_index = load_part_a_revision_index(part_a_path, revision)
    report = validate_manifest(
        training_path,
        field_paths_from_config(data_config),
        path_roots_from_config(data_config),
        check_audio=check_audio,
        known_part_a_revisions=part_a_index,
        default_part_a_revision=revision,
    )
    # The pair must not merely cite an approved ID: its source waveform must be
    # the exact audio belonging to that Part-A record. Compare bytes so a copied
    # file in the training-pair tree is permitted while substitutions are not.
    audio_index = load_part_a_audio_index(
        part_a_path,
        path_roots_from_config(data_config).source_root,
    )
    checked_entries = []
    for entry in report.entries:
        errors = list(entry.errors)
        pair = entry.record
        if pair is not None:
            approved_audio = audio_index.get(pair.part_a_record_id)
            if approved_audio is None:
                errors.append(
                    f"Part-A record {pair.part_a_record_id!r} has no indexed source audio"
                )
            elif not approved_audio.is_file():
                errors.append(
                    f"approved Part-A source WAV is missing locally: {approved_audio}"
                )
            elif not pair.source_audio.is_file():
                errors.append(
                    f"pair source WAV is missing locally: {pair.source_audio}"
                )
            elif sha256_file(approved_audio) != sha256_file(pair.source_audio):
                errors.append(
                    f"pair source audio bytes do not match Part-A record "
                    f"{pair.part_a_record_id!r}"
                )
        checked_entries.append(replace(entry, errors=tuple(errors)))
    report = replace(report, entries=tuple(checked_entries))
    return report, part_a_index


def iter_training_pairs(
    config: Mapping[str, Any],
    *,
    limit: int | None = None,
) -> Iterator[PairRecord]:
    """Yield configured pairs without changing or fetching any waveform."""
    data_config = config["data"]
    training_path = Path(data_config["training_manifest"]).expanduser()
    if not training_path.is_file():
        raise FileNotFoundError(f"Training-pair manifest not found: {training_path}")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    paths = field_paths_from_config(data_config)
    roots = path_roots_from_config(data_config)
    for index, pair in enumerate(iter_pairs(training_path, paths, roots)):
        if limit is not None and index >= limit:
            break
        yield pair


def load_target_waveform(pair: Any, sample_rate: int = 24_000) -> Tensor:
    """English target as the model must hear it: the WAV, padded by the pair's
    causal plan (apply_plan) when present. Silence is inserted in the waveform,
    never in the Mimi token domain.
    """
    import sys
    from pathlib import Path
    for _root in Path(__file__).resolve().parents:
        if (_root / "training_pair_construction").is_dir():
            sys.path.insert(0, str(_root))
            break
    from training_pair_construction import apply_plan

    waveform = load_mono_float32_wav(pair.target_audio, sample_rate=sample_rate)
    plan = getattr(pair, "target_plan", None)
    if not plan:
        return waveform

    padded = apply_plan(waveform.reshape(-1).numpy(), sample_rate, plan)
    return torch.from_numpy(np.ascontiguousarray(padded, dtype=np.float32)).reshape(1, 1, -1)


def load_source_waveform(pair: Any, sample_rate: int = 24_000) -> Tensor:
    """Hindi source as the model must hear it: the WAV, cut at the pair plan's
    ``source_end_s`` when present (v2: trailing silence capped at 1 s after the
    last Hindi word). Source EOS then follows the cut, as at a real clip end."""
    waveform = load_mono_float32_wav(pair.source_audio, sample_rate=sample_rate)
    end = (getattr(pair, "target_plan", None) or {}).get("source_end_s")
    if end is None:
        return waveform
    samples = max(1, int(round(float(end) * sample_rate)))
    return waveform[..., :samples] if samples < waveform.shape[-1] else waveform


def load_mono_float32_wav(path: str | Path, sample_rate: int = 24_000) -> Tensor:
    """Read a validated WAV as `[1, 1, samples]` float32 without audio transforms."""
    audio_path = Path(path)
    try:
        samples, actual_rate = sf.read(
            str(audio_path), dtype="float32", always_2d=True
        )
    except Exception as exc:
        raise ValueError(f"Could not decode {audio_path}: {exc}") from exc
    if actual_rate != sample_rate:
        raise ValueError(
            f"{audio_path}: sample rate is {actual_rate}, expected {sample_rate}; "
            "resampling is disabled"
        )
    if samples.ndim != 2 or samples.shape[1] != 1:
        raise ValueError(
            f"{audio_path}: expected mono waveform, got shape {samples.shape}; "
            "downmixing is disabled"
        )
    if samples.shape[0] == 0:
        raise ValueError(f"{audio_path}: waveform is empty")
    if not np.isfinite(samples).all():
        raise ValueError(f"{audio_path}: waveform contains non-finite samples")
    # The returned tensor is the untrimmed, unshifted full file, including silence.
    return torch.from_numpy(samples.T.copy()).unsqueeze(0)


def manifest_summary(report: ManifestValidationReport) -> dict[str, Any]:
    """Create a small JSON-serializable validator summary."""
    source_durations = [
        entry.source_audio.duration_seconds
        for entry in report.entries
        if entry.source_audio is not None
        and entry.source_audio.duration_seconds is not None
    ]
    target_durations = [
        entry.target_audio.duration_seconds
        for entry in report.entries
        if entry.target_audio is not None
        and entry.target_audio.duration_seconds is not None
    ]

    def distribution(values: list[float]) -> dict[str, float | int | None]:
        if not values:
            return {
                "count": 0,
                "min": None,
                "median": None,
                "mean": None,
                "max": None,
            }
        array = np.asarray(values, dtype=np.float64)
        return {
            "count": int(array.size),
            "min": float(array.min()),
            "median": float(np.median(array)),
            "mean": float(array.mean()),
            "max": float(array.max()),
        }

    return {
        "manifest": str(report.manifest_path),
        "rows_seen": report.rows_seen,
        "valid_count": report.valid_count,
        "error_count": report.error_count,
        "missing_audio_files": [str(path) for path in report.missing_files],
        "source_duration_seconds": distribution(source_durations),
        "target_duration_seconds": distribution(target_durations),
    }
