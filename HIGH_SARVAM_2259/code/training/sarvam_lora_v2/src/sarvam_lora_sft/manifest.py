"""Configurable JSONL training-pair parsing and local validation."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

from .audio_validation import (
    AudioValidationConfig,
    AudioValidationResult,
    inspect_audio,
)


# Logical names are stable API; their JSON paths are supplied by the caller.
_REQUIRED_PATHS = {
    "pair_id",
    "part_a_record_id",
    "source_audio",
    "target_audio",
    "target_text",
    "target_words",
    "bulbul_model",
    "bulbul_voice",
    "bulbul_language_code",
    "bulbul_sample_rate",
    "bulbul_pace",
    "bulbul_temperature",
    "span_start",
    "span_end",
}

_EXPECTED_BULBUL_MODEL = "bulbul:v3"
_EXPECTED_BULBUL_VOICE = "shubh"
_EXPECTED_BULBUL_LANGUAGE_CODE = "en-IN"
_EXPECTED_BULBUL_SAMPLE_RATE = 24_000
_MAX_SOURCE_DURATION_SECONDS = 60.0


class ManifestValidationError(ValueError):
    """A JSONL row does not satisfy the configured training-pair contract."""


@dataclass(frozen=True)
class FieldPaths:
    """Mapping from logical record fields to dotted JSON object paths.

    The span collection is selected by ``target_words``. ``span_start``,
    ``span_end`` and optional ``span_text`` are paths evaluated against each
    span object. This deliberately leaves the manifest's physical schema to
    the caller. Logical field names follow the training config's field-map
    names, except ``bulbul_language_code`` which is intentionally explicit.
    """

    paths: Mapping[str, str | None]

    def __post_init__(self) -> None:
        missing = sorted(_REQUIRED_PATHS - set(self.paths))
        if missing:
            raise ValueError(f"field path mapping is missing logical fields: {missing}")
        for key, value in self.paths.items():
            if value is None and key in {"source_revision", "span_text"}:
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"field path for {key!r} must be a non-empty string")
            if any(not part for part in value.split(".")):
                raise ValueError(f"field path for {key!r} has an empty dotted segment")

    @classmethod
    def from_mapping(cls, paths: Mapping[str, str | None]) -> "FieldPaths":
        return cls(dict(paths))

    def get(self, record: Mapping[str, Any], logical_name: str) -> Any:
        return _get_path(record, self.paths[logical_name], logical_name)

    def get_span(self, span: Mapping[str, Any], logical_name: str) -> Any:
        return _get_path(span, self.paths[logical_name], logical_name)

    def get_optional(self, record: Mapping[str, Any], logical_name: str) -> Any:
        path = self.paths.get(logical_name)
        return None if path is None else _get_optional_path(record, path)

    def get_span_optional(
        self, span: Mapping[str, Any], logical_name: str
    ) -> Any:
        path = self.paths.get(logical_name)
        return None if path is None else _get_optional_path(span, path)


@dataclass(frozen=True)
class PathRoots:
    """Optional roots for resolving the two audio path fields.

    Relative roots are interpreted from the JSONL manifest's directory.
    Without a configured root, each relative audio path is also interpreted
    from that directory.
    """

    source_root: Path | str | None = None
    target_root: Path | str | None = None


@dataclass(frozen=True)
class WordSpan:
    start: float
    end: float
    text: str | None = None


@dataclass(frozen=True)
class PairRecord:
    pair_id: str
    part_a_record_id: str
    source_revision: str | None
    source_audio: Path
    target_audio: Path
    target_text: str
    target_words: tuple[WordSpan, ...]
    bulbul_model: str
    bulbul_voice: str
    bulbul_language_code: str
    bulbul_sample_rate: int
    bulbul_pace: float
    bulbul_temperature: float
    line_number: int
    # Causal plan for the English target (head_frames, insertions, ...): the
    # head-trimmed WAV is padded with apply_plan() before Mimi encoding and the
    # target_words are already on the padded clock. None = use the WAV as is.
    target_plan: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class ValidationEntry:
    line_number: int
    pair_id: str | None
    record: PairRecord | None
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    source_audio: AudioValidationResult | None = None
    target_audio: AudioValidationResult | None = None

    @property
    def valid(self) -> bool:
        return not self.errors


@dataclass(frozen=True)
class ManifestValidationReport:
    manifest_path: Path
    entries: tuple[ValidationEntry, ...]

    @property
    def rows_seen(self) -> int:
        return len(self.entries)

    @property
    def valid_count(self) -> int:
        return sum(entry.valid for entry in self.entries)

    @property
    def error_count(self) -> int:
        return sum(not entry.valid for entry in self.entries)

    @property
    def missing_files(self) -> tuple[Path, ...]:
        missing: list[Path] = []
        for entry in self.entries:
            for result in (entry.source_audio, entry.target_audio):
                if result and "audio file is missing" in result.errors:
                    missing.append(result.path)
        return tuple(missing)


def iter_pairs(
    manifest_path: str | Path,
    fields: FieldPaths | Mapping[str, str | None],
    roots: PathRoots = PathRoots(),
) -> Iterator[PairRecord]:
    """Yield parsed records, raising a line-qualified error on invalid rows."""

    path = Path(manifest_path)
    field_paths = _coerce_fields(fields)
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                if not isinstance(raw, Mapping):
                    raise ManifestValidationError("row must be a JSON object")
                yield _parse_record(raw, field_paths, roots, path, line_number)
            except (json.JSONDecodeError, ManifestValidationError, TypeError, ValueError) as exc:
                raise ManifestValidationError(f"line {line_number}: {exc}") from exc


def validate_manifest(
    manifest_path: str | Path,
    fields: FieldPaths | Mapping[str, str | None],
    roots: PathRoots = PathRoots(),
    audio_config: AudioValidationConfig = AudioValidationConfig(),
    *,
    check_audio: bool = True,
    known_part_a_revisions: Mapping[str, str] | None = None,
    default_part_a_revision: str | None = None,
) -> ManifestValidationReport:
    """Validate every nonblank row and optionally inspect local audio files.

    This function performs no network access. Missing audio is reported as a
    validation error, and rows are still represented in the report. When an
    offline ``known_part_a_revisions`` index is supplied, each pair's Part-A
    record ID and row-level source revision (or ``default_part_a_revision``)
    must match that index exactly. The default is run-level provenance, not a
    row field. English
    target-word spans are in seconds and are checked against the target WAV;
    the 60-second maximum applies only to the source WAV.
    """

    path = Path(manifest_path)
    field_paths = _coerce_fields(fields)
    entries: list[ValidationEntry] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                if not isinstance(raw, Mapping):
                    raise ManifestValidationError("row must be a JSON object")
                record = _parse_record(raw, field_paths, roots, path, line_number)
            except (json.JSONDecodeError, ManifestValidationError, TypeError, ValueError) as exc:
                entries.append(
                    ValidationEntry(
                        line_number=line_number,
                        pair_id=None,
                        record=None,
                        errors=(str(exc),),
                        warnings=(),
                    )
                )
                continue

            errors: list[str] = []
            warnings: list[str] = []
            if record.pair_id in seen_ids:
                errors.append(f"duplicate pair_id {record.pair_id!r}")
            seen_ids.add(record.pair_id)
            if known_part_a_revisions is not None:
                expected_revision = known_part_a_revisions.get(record.part_a_record_id)
                if expected_revision is None:
                    errors.append(
                        f"part_a_record_id {record.part_a_record_id!r} is not present in the "
                        "supplied Part-A reference index"
                    )
                else:
                    actual_revision = record.source_revision or default_part_a_revision
                    if actual_revision is None:
                        errors.append(
                            f"no row-level source_revision or default_part_a_revision "
                            f"is available to check part_a_record_id "
                            f"{record.part_a_record_id!r}"
                        )
                    elif expected_revision != actual_revision:
                        errors.append(
                            f"Part-A revision {actual_revision!r} does not match "
                            f"revision {expected_revision!r} for part_a_record_id "
                            f"{record.part_a_record_id!r}"
                        )

            source_result = target_result = None
            if check_audio:
                source_result = inspect_audio(record.source_audio, audio_config)
                target_result = inspect_audio(record.target_audio, audio_config)
                errors.extend(
                    f"source_audio: {message}" for message in source_result.errors
                )
                errors.extend(
                    f"target_audio: {message}" for message in target_result.errors
                )
                warnings.extend(
                    f"source_audio: {message}" for message in source_result.warnings
                )
                warnings.extend(
                    f"target_audio: {message}" for message in target_result.warnings
                )
                if (
                    source_result.duration_seconds is not None
                    and source_result.duration_seconds > _MAX_SOURCE_DURATION_SECONDS
                ):
                    errors.append(
                        f"source_audio duration is {source_result.duration_seconds:.9g}s; "
                        f"maximum is {_MAX_SOURCE_DURATION_SECONDS:g}s"
                    )
                source_end = (record.target_plan or {}).get("source_end_s")
                if (
                    source_end is not None
                    and source_result.duration_seconds is not None
                    and float(source_end) > source_result.duration_seconds + 1e-3
                ):
                    errors.append(
                        f"target_plan.source_end_s {source_end}s is after the source audio end "
                        f"{source_result.duration_seconds:.9g}s"
                    )
                if target_result.duration_seconds is not None:
                    # With a causal plan the words are on the padded clock.
                    padded = target_result.duration_seconds + plan_added_seconds(
                        record.target_plan
                    )
                    for index, span in enumerate(record.target_words):
                        if span.end > padded + 1e-6:
                            errors.append(
                                f"target_words[{index}] ends at {span.end}s, "
                                f"after target audio duration "
                                f"{padded:.9g}s"
                            )

            entries.append(
                ValidationEntry(
                    line_number=line_number,
                    pair_id=record.pair_id,
                    record=record,
                    errors=tuple(errors),
                    warnings=tuple(warnings),
                    source_audio=source_result,
                    target_audio=target_result,
                )
            )
    return ManifestValidationReport(path, tuple(entries))


def _coerce_fields(
    fields: FieldPaths | Mapping[str, str | None],
) -> FieldPaths:
    return fields if isinstance(fields, FieldPaths) else FieldPaths.from_mapping(fields)


def _parse_record(
    raw: Mapping[str, Any],
    fields: FieldPaths,
    roots: PathRoots,
    manifest_path: Path,
    line_number: int,
) -> PairRecord:
    pair_id = _required_string(fields.get(raw, "pair_id"), "pair_id")
    part_a_record_id = _required_string(
        fields.get(raw, "part_a_record_id"), "part_a_record_id"
    )
    source_revision = None
    if fields.paths.get("source_revision") is not None:
        revision_value = fields.get_optional(raw, "source_revision")
        if revision_value is not None and (
            not isinstance(revision_value, str) or not revision_value.strip()
        ):
            raise ManifestValidationError("source_revision must be a non-empty string")
        if revision_value is not None:
            source_revision = revision_value.strip()
    target_text = fields.get(raw, "target_text")
    if not isinstance(target_text, str) or not target_text.strip():
        raise ManifestValidationError("target_text must be a non-empty string")

    bulbul_model = _required_exact_string(
        fields.get(raw, "bulbul_model"), "bulbul_model", _EXPECTED_BULBUL_MODEL
    )
    bulbul_voice = _required_exact_string(
        fields.get(raw, "bulbul_voice"), "bulbul_voice", _EXPECTED_BULBUL_VOICE
    )
    bulbul_language_code = _required_exact_string(
        fields.get(raw, "bulbul_language_code"),
        "bulbul_language_code",
        _EXPECTED_BULBUL_LANGUAGE_CODE,
    )
    bulbul_sample_rate = _exact_integer(
        fields.get(raw, "bulbul_sample_rate"),
        "bulbul_sample_rate",
        _EXPECTED_BULBUL_SAMPLE_RATE,
    )
    bulbul_pace = _finite_number(fields.get(raw, "bulbul_pace"), "bulbul_pace")
    bulbul_temperature = _finite_number(
        fields.get(raw, "bulbul_temperature"), "bulbul_temperature"
    )

    raw_spans = fields.get(raw, "target_words")
    if not isinstance(raw_spans, list) or not raw_spans:
        raise ManifestValidationError("target_words must be a non-empty array")
    spans: list[WordSpan] = []
    previous_start = -math.inf
    for index, raw_span in enumerate(raw_spans):
        if not isinstance(raw_span, Mapping):
            raise ManifestValidationError(f"target_words[{index}] must be an object")
        start = _finite_number(fields.get_span(raw_span, "span_start"), f"span {index} start")
        end = _finite_number(fields.get_span(raw_span, "span_end"), f"span {index} end")
        if start < 0:
            raise ManifestValidationError(f"target_words[{index}] start must be >= 0")
        if end <= start:
            raise ManifestValidationError(
                f"target_words[{index}] end must be greater than start"
            )
        if start < previous_start:
            raise ManifestValidationError(
                f"target_words[{index}] start {start}s is earlier than the "
                f"previous start {previous_start}s"
            )
        previous_start = start
        text = None
        if fields.paths.get("span_text") is not None:
            value = fields.get_span_optional(raw_span, "span_text")
            if value is not None:
                text = _required_string(value, f"target_words[{index}] text")
        spans.append(WordSpan(start, end, text))

    source_audio = _resolve_audio_path(
        fields.get(raw, "source_audio"),
        roots.source_root,
        manifest_path.parent,
        "source_audio",
    )
    target_audio = _resolve_audio_path(
        fields.get(raw, "target_audio"),
        roots.target_root,
        manifest_path.parent,
        "target_audio",
    )
    return PairRecord(
        pair_id=pair_id,
        part_a_record_id=part_a_record_id,
        source_revision=source_revision,
        source_audio=source_audio,
        target_audio=target_audio,
        target_text=target_text,
        target_words=tuple(spans),
        bulbul_model=bulbul_model,
        bulbul_voice=bulbul_voice,
        bulbul_language_code=bulbul_language_code,
        bulbul_sample_rate=bulbul_sample_rate,
        bulbul_pace=bulbul_pace,
        bulbul_temperature=bulbul_temperature,
        line_number=line_number,
        target_plan=_parse_plan(fields.get_optional(raw, "target_plan")),
    )


def _parse_plan(value: Any) -> Mapping[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ManifestValidationError("target_plan must be an object")
    head = value.get("head_frames")
    if isinstance(head, bool) or not isinstance(head, int) or head < 0:
        raise ManifestValidationError("target_plan.head_frames must be a non-negative integer")
    insertions = value.get("insertions")
    if not isinstance(insertions, list):
        raise ManifestValidationError("target_plan.insertions must be a list")
    previous = -math.inf
    for index, item in enumerate(insertions):
        if (
            not isinstance(item, (list, tuple))
            or len(item) != 2
            or not isinstance(item[1], int)
            or isinstance(item[1], bool)
            or item[1] <= 0
        ):
            raise ManifestValidationError(f"target_plan.insertions[{index}] must be [cut_s, frames>0]")
        cut = _finite_number(item[0], f"target_plan.insertions[{index}] cut")
        if cut < previous or cut < 0:
            raise ManifestValidationError("target_plan.insertions must be ordered and non-negative")
        previous = cut
    tail = value.get("tail_frames", 0)
    if isinstance(tail, bool) or not isinstance(tail, int) or tail < 0:
        raise ManifestValidationError("target_plan.tail_frames must be a non-negative integer")
    fade = value.get("fade_ms", 0)
    if isinstance(fade, bool) or not isinstance(fade, (int, float)) or not 0 <= fade <= 50:
        raise ManifestValidationError("target_plan.fade_ms must be a number from 0 to 50")
    if value.get("source_end_s") is not None:
        end = value["source_end_s"]
        if isinstance(end, bool) or not isinstance(end, (int, float)) or not math.isfinite(end) or end <= 0:
            raise ManifestValidationError("target_plan.source_end_s must be a positive number")
    return dict(value)


def plan_added_seconds(plan: Mapping[str, Any] | None, frame_s: float = 0.08) -> float:
    """Exact seconds apply_plan() adds (head + insertions + optional v9 tail)."""
    if not plan:
        return 0.0
    return (int(plan["head_frames"]) + sum(int(f) for _, f in plan["insertions"])
            + int(plan.get("tail_frames", 0) or 0)) * frame_s


def _get_path(record: Mapping[str, Any], dotted_path: str, logical_name: str) -> Any:
    value: Any = record
    for segment in dotted_path.split("."):
        if not isinstance(value, Mapping) or segment not in value:
            raise ManifestValidationError(
                f"required logical field {logical_name!r} not found at {dotted_path!r}"
            )
        value = value[segment]
    if value is None:
        raise ManifestValidationError(f"required logical field {logical_name!r} is null")
    return value


def _get_optional_path(record: Mapping[str, Any], dotted_path: str) -> Any:
    value: Any = record
    for segment in dotted_path.split("."):
        if not isinstance(value, Mapping) or segment not in value:
            return None
        value = value[segment]
        if value is None:
            return None
    return value


def _required_string(value: Any, logical_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ManifestValidationError(f"{logical_name} must be a non-empty string")
    return value.strip()


def _required_exact_string(value: Any, logical_name: str, expected: str) -> str:
    if not isinstance(value, str) or value != expected:
        raise ManifestValidationError(
            f"{logical_name} must be exactly {expected!r}, got {value!r}"
        )
    return value


def _exact_integer(value: Any, logical_name: str, expected: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ManifestValidationError(f"{logical_name} must be exactly {expected}")
    if not math.isfinite(float(value)) or value != expected:
        raise ManifestValidationError(
            f"{logical_name} must be exactly {expected}, got {value!r}"
        )
    return expected


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ManifestValidationError(f"{label} must be a number")
    converted = float(value)
    if not math.isfinite(converted):
        raise ManifestValidationError(f"{label} must be finite")
    return converted


def _resolve_audio_path(
    value: Any,
    configured_root: Path | str | None,
    manifest_dir: Path,
    logical_name: str,
) -> Path:
    raw_path = _required_string(value, logical_name)
    if "://" in raw_path:
        raise ManifestValidationError(
            f"{logical_name} must be a local path; remote references are not fetched"
        )
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate.resolve()
    base = Path(configured_root) if configured_root is not None else manifest_dir
    if not base.is_absolute():
        base = manifest_dir / base
    return (base / candidate).resolve()
