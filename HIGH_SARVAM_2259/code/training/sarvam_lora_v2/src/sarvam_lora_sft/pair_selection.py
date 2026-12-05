"""Deterministic, offline selection of Hindi/English training pairs."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Mapping


HINDI_REPO_ID = "team2-2-59/sarvam-midterm-dataset"
ENGLISH_REPO_ID = "team2-2-59/sarvam-midterm-dataset"
SELECTION_VERSION = "strict-qwen-alignment-v1"
_MAX_SOURCE_DURATION_SECONDS = 60.0
WORD_SPAN_POLICIES = ("strict", "repair")
# Width given to a zero-width / reversed aligner span when repairing it. Only a
# word's *start* frame feeds the text stream; the end only has to be valid.
DEFAULT_MIN_REPAIRED_SPAN_SECONDS = 0.04


class PairSelectionError(ValueError):
    """Input datasets cannot be joined or selected under the pairing contract."""


def prepare_pair_manifest(
    *,
    hindi_manifest: str | Path,
    english_metadata_dir: str | Path,
    english_alignments_dir: str | Path,
    english_alignment_manifest: str | Path,
    english_synthesis_config: str | Path,
    output_path: str | Path,
    part_a_revision: str,
    part_b_revision: str,
    sample_size: int | None = 2_000,
    seed: int = 42,
    overwrite: bool = False,
    word_span_policy: str = "strict",
    min_repaired_span_seconds: float = DEFAULT_MIN_REPAIRED_SPAN_SECONDS,
    causal_filter: bool = False,
    causal_margin_seconds: float = 0.0,
) -> dict[str, Any]:
    """Join pinned dataset records by ``id`` and write a seeded JSONL sample.

    Only local metadata files are read. Audio is never downloaded or opened.
    Records are eligible only when the source has one nonempty Hindi sentence,
    its English translation exactly matches the aligned English transcript,
    the target metadata and alignment agree, and every forced-alignment word
    has a valid positive-width span inside the target duration.

    ``sample_size=None`` keeps every eligible record (still hash-ranked).

    ``word_span_policy="repair"`` keeps records whose only span defect is a
    zero-width/reversed span or an end past the clip: such an end is clamped to
    the clip and widened to ``min_repaired_span_seconds``. Starts are never
    moved, so the text-stream frame of every word is unchanged; records with a
    negative/unordered start or a start outside the clip are still excluded.

    ``causal_filter=True`` uses the Hindi ``hi_words`` times and excludes pairs
    whose English starts before the Hindi speech starts, or whose last English
    word ends before the last Hindi word ends (+ ``causal_margin_seconds``):
    such a target finishes the translation before the speaker finishes.
    """

    if not isinstance(part_a_revision, str) or not part_a_revision.strip():
        raise PairSelectionError("part_a_revision must be a pinned dataset commit")
    if not isinstance(part_b_revision, str) or not part_b_revision.strip():
        raise PairSelectionError("part_b_revision must be a pinned dataset commit")
    if sample_size is not None and (
        isinstance(sample_size, bool)
        or not isinstance(sample_size, int)
        or sample_size <= 0
    ):
        raise PairSelectionError("sample_size must be a positive integer or None (all)")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise PairSelectionError("seed must be an integer")
    if word_span_policy not in WORD_SPAN_POLICIES:
        raise PairSelectionError(
            f"word_span_policy must be one of {WORD_SPAN_POLICIES}, got {word_span_policy!r}"
        )
    min_span = _finite_number(min_repaired_span_seconds)
    if min_span is None or min_span <= 0:
        raise PairSelectionError("min_repaired_span_seconds must be a positive number")
    causal_margin = _finite_number(causal_margin_seconds)
    if causal_margin is None:
        raise PairSelectionError("causal_margin_seconds must be a finite number")
    selection_version = SELECTION_VERSION
    if word_span_policy == "repair":
        selection_version += "+repaired-spans"
    if causal_filter:
        selection_version += "+causal"

    hindi_path = Path(hindi_manifest).expanduser().resolve()
    metadata_dir = Path(english_metadata_dir).expanduser().resolve()
    alignments_dir = Path(english_alignments_dir).expanduser().resolve()
    alignment_manifest_path = Path(english_alignment_manifest).expanduser().resolve()
    synthesis_config_path = Path(english_synthesis_config).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    summary_output = output.with_name(f"{output.stem}.summary.json")
    reference_output = output.with_name(f"{output.stem}.part_a_reference.jsonl")

    if not hindi_path.is_file():
        raise FileNotFoundError(f"Hindi manifest not found: {hindi_path}")
    if not alignment_manifest_path.is_file():
        raise FileNotFoundError(
            f"English alignment manifest not found: {alignment_manifest_path}"
        )
    if not synthesis_config_path.is_file():
        raise FileNotFoundError(
            f"English synthesis config not found: {synthesis_config_path}"
        )
    if not metadata_dir.is_dir() or not alignments_dir.is_dir():
        raise FileNotFoundError("English metadata and alignment shard directories are required")

    input_paths = {
        hindi_path,
        alignment_manifest_path,
        synthesis_config_path,
        *metadata_dir.glob("*.jsonl"),
        *alignments_dir.glob("*.jsonl"),
    }
    if output in input_paths or summary_output in input_paths or reference_output in input_paths:
        raise PairSelectionError("output path must not overwrite an input file")
    if not overwrite and any(
        path.exists() for path in (output, summary_output, reference_output)
    ):
        raise FileExistsError(
            f"Refusing to overwrite generated selection outputs next to {output}; "
            "pass overwrite=True to replace them"
        )

    alignment_info = _read_json_object(alignment_manifest_path)
    if alignment_info.get("status") != "complete":
        raise PairSelectionError("English alignment manifest is not marked complete")
    if alignment_info.get("dataset", {}).get("repo_id") != ENGLISH_REPO_ID:
        raise PairSelectionError("English alignment manifest names an unexpected dataset repo")

    synthesis_info = _read_json_object(synthesis_config_path)
    synthesis = _synthesis_fields(synthesis_info)

    hindi_records = _read_jsonl_index(hindi_path)
    metadata_records = _read_shard_index(metadata_dir, "English metadata")
    alignment_records = _read_shard_index(alignments_dir, "English alignment")
    metadata_files = sorted(metadata_dir.glob("*.jsonl"))
    alignment_files = sorted(alignments_dir.glob("*.jsonl"))
    if not metadata_files or not alignment_files:
        raise PairSelectionError("English metadata and alignment shard directories are empty")

    exclusion_counts: Counter[str] = Counter()
    eligible: list[dict[str, Any]] = []
    repaired_records = 0
    repaired_words = 0
    for record_id, hindi in hindi_records.items():
        metadata = metadata_records.get(record_id)
        alignment = alignment_records.get(record_id)
        word_repairs = 0
        if word_span_policy == "repair" and alignment is not None:
            repaired = _repair_word_spans(
                alignment.get("words"), _finite_number(alignment.get("duration")), min_span
            )
            if repaired is not None and repaired[1]:
                alignment = {**alignment, "words": repaired[0]}
                word_repairs = repaired[1]
        reasons = _ineligibility_reasons(hindi, metadata, alignment)
        if causal_filter and not reasons:
            reasons = _causality_reasons(hindi, alignment, causal_margin)
        exclusion_counts.update(reasons)
        if not reasons:
            record = _pair_record(
                record_id,
                hindi,
                metadata,
                alignment,
                part_a_revision.strip(),
                part_b_revision.strip(),
                synthesis,
            )
            if word_span_policy == "repair":
                record["part_b"]["word_span_repairs"] = word_repairs
            if word_repairs:
                repaired_records += 1
                repaired_words += word_repairs
            eligible.append(record)

    if sample_size is None:
        sample_size = len(eligible)
        if sample_size == 0:
            raise PairSelectionError("no record passes the pairing and alignment checks")
    if sample_size > len(eligible):
        raise PairSelectionError(
            f"requested {sample_size} pairs but only {len(eligible)} pass the "
            "strict pairing and alignment checks"
        )

    # Hash ranking is stable across Python versions and independent of shard
    # order or filesystem enumeration.
    eligible.sort(key=lambda row: row["id"])
    ranked = sorted(
        eligible,
        key=lambda row: hashlib.sha256(
            f"{seed}\0{row['id']}".encode("utf-8")
        ).digest(),
    )
    selected = ranked[:sample_size]
    for rank, row in enumerate(selected, start=1):
        row["selection"] = {
            "version": selection_version,
            "strategy": "sha256_rank_without_replacement",
            "seed": seed,
            "sample_size": sample_size,
            "rank": rank,
            "rank_sha256": hashlib.sha256(
                f"{seed}\0{row['id']}".encode("utf-8")
            ).hexdigest(),
        }

    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_bytes = b"".join(
        (
            json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
        ).encode("utf-8")
        for row in selected
    )
    reference_bytes = b"".join(
        (
            json.dumps(
                {"id": row["part_a"]["record_id"], "audio": row["part_a"]["audio"]},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
        for row in selected
    )
    source_corpora = Counter(row["part_a"]["source"].get("corpus", "unknown") for row in selected)
    selected_ids = [row["id"] for row in selected]
    summary: dict[str, Any] = {
        "selection_version": selection_version,
        "selection_options": {
            "word_span_policy": word_span_policy,
            "min_repaired_span_seconds": min_span,
            "causal_filter": bool(causal_filter),
            "causal_margin_seconds": causal_margin,
        },
        "word_span_repairs": {
            "eligible_records_repaired": repaired_records,
            "eligible_words_repaired": repaired_words,
        },
        "source_dataset": {
            "repo_id": HINDI_REPO_ID,
            "revision": part_a_revision.strip(),
            "manifest": "manifest.jsonl",
            "manifest_sha256": _sha256_file(hindi_path),
            "records": len(hindi_records),
        },
        "target_dataset": {
            "repo_id": ENGLISH_REPO_ID,
            "revision": part_b_revision.strip(),
            "alignment_manifest": (
                "english_target_audio_silence_corrected/_meta_alignments/manifest.json"
            ),
            "alignment_manifest_sha256": _sha256_file(alignment_manifest_path),
            "synthesis_config_sha256": _sha256_file(synthesis_config_path),
            "metadata_shards": len(metadata_files),
            "alignment_shards": len(alignment_files),
            "metadata_records": len(metadata_records),
            "alignment_records": len(alignment_records),
        },
        "join": {
            "key": "id",
            "shared_ids": len(
                hindi_records.keys() & metadata_records.keys() & alignment_records.keys()
            ),
        },
        "selection": {
            "seed": seed,
            "requested": sample_size,
            "eligible": len(eligible),
            "selected": len(selected),
            "strategy": "sha256_rank_without_replacement",
            "selected_ids": selected_ids,
            "selected_source_corpora": dict(sorted(source_corpora.items())),
        },
        "exclusion_counts_nonexclusive": dict(sorted(exclusion_counts.items())),
        "input_shards_sha256": {
            f"metadata/{path.relative_to(metadata_dir)}": _sha256_file(path)
            for path in metadata_files
        }
        | {
            f"alignments/{path.relative_to(alignments_dir)}": _sha256_file(path)
            for path in alignment_files
        },
        "part_a_reference": {
            "manifest": reference_output.name,
            "records": len(selected),
            "sha256": hashlib.sha256(reference_bytes).hexdigest(),
            "note": "selected-ID reference index derived from the pinned Hindi manifest",
        },
        "output": {
            "manifest": output.name,
            "records": len(selected),
            "sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "summary": summary_output.name,
        },
        "audio_validation": "not performed; audio files were not read or downloaded",
    }

    _write_outputs(
        [
            (output, manifest_bytes),
            (reference_output, reference_bytes),
            (
                summary_output,
                (
                    json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True)
                    + "\n"
                ).encode("utf-8"),
            ),
        ],
        overwrite=overwrite,
    )
    return summary


def _ineligibility_reasons(
    hindi: Mapping[str, Any],
    metadata: Mapping[str, Any] | None,
    alignment: Mapping[str, Any] | None,
) -> list[str]:
    reasons: list[str] = []
    if metadata is None:
        reasons.append("missing_english_metadata")
    if alignment is None:
        reasons.append("missing_english_alignment")
    if metadata is None or alignment is None:
        return reasons

    if alignment.get("status") != "success":
        reasons.append("alignment_status_not_success")
    if metadata.get("file_name") != alignment.get("file_name"):
        reasons.append("target_audio_path_mismatch")
    if not _same_finite_number(metadata.get("duration"), alignment.get("duration")):
        reasons.append("target_duration_mismatch")

    source_audio = hindi.get("audio")
    if not _safe_repo_path(source_audio):
        reasons.append("invalid_source_audio_path")
    source_duration = _finite_number(hindi.get("duration"))
    if (
        source_duration is None
        or source_duration <= 0
        or source_duration > _MAX_SOURCE_DURATION_SECONDS
    ):
        reasons.append("invalid_source_duration")

    sentences = hindi.get("sentences")
    if not isinstance(sentences, list) or len(sentences) != 1:
        reasons.append("unexpected_hindi_sentence_count")
        hindi_sentence: Mapping[str, Any] = {}
    elif not isinstance(sentences[0], Mapping):
        reasons.append("invalid_hindi_sentence")
        hindi_sentence = {}
    else:
        hindi_sentence = sentences[0]
    if not _nonempty_text(hindi_sentence.get("hi_text")):
        reasons.append("missing_hindi_text")

    target_text = alignment.get("en_text")
    if not _nonempty_text(target_text):
        reasons.append("missing_target_text")
    if not _nonempty_text(hindi_sentence.get("en_text")) or (
        isinstance(target_text, str)
        and hindi_sentence.get("en_text", "").strip() != target_text.strip()
    ):
        reasons.append("english_transcript_mismatch")

    target_audio = alignment.get("file_name")
    if not _safe_repo_path(target_audio):
        reasons.append("invalid_target_audio_path")
    target_duration = _finite_number(alignment.get("duration"))
    if target_duration is None or target_duration <= 0:
        reasons.append("invalid_target_duration")

    words = alignment.get("words")
    metadata_words = metadata.get("words")
    if not isinstance(words, list) or not words:
        reasons.append("empty_alignment_words")
    elif not _valid_word_spans(words, target_duration):
        reasons.append("invalid_word_spans")
    if isinstance(words, list) and isinstance(metadata_words, list):
        if _word_texts(words) != _word_texts(metadata_words):
            reasons.append("metadata_alignment_token_mismatch")
    else:
        reasons.append("missing_metadata_words")
    if not isinstance(words, list) or alignment.get("num_words") != len(words):
        reasons.append("alignment_word_count_mismatch")

    return reasons


def _valid_word_spans(words: list[Any], duration: float | None) -> bool:
    if duration is None:
        return False
    previous_start = -math.inf
    for word in words:
        if not isinstance(word, Mapping) or not _nonempty_text(word.get("word")):
            return False
        start = _finite_number(word.get("start"))
        end = _finite_number(word.get("end"))
        if (
            start is None
            or end is None
            or start < 0
            or end <= start
            or start < previous_start
            or end > duration
        ):
            return False
        previous_start = start
    return True


def _repair_word_spans(
    words: Any, duration: float | None, min_span: float
) -> tuple[list[dict[str, Any]], int] | None:
    """Clamp/widen bad span ends without moving any start; None if unrepairable."""
    if duration is None or duration <= 0 or not isinstance(words, list) or not words:
        return None
    repaired: list[dict[str, Any]] = []
    changes = 0
    previous_start = -math.inf
    for word in words:
        if not isinstance(word, Mapping):
            return None
        start = _finite_number(word.get("start"))
        end = _finite_number(word.get("end"))
        if start is None or end is None or start < 0 or start >= duration:
            return None
        if start < previous_start:
            return None
        previous_start = start
        new_end = min(end, duration)
        if new_end <= start:
            new_end = min(start + min_span, duration)
        new_end = round(new_end, 6)
        if new_end <= start:
            return None
        if new_end != end:
            changes += 1
            word = {**word, "end": new_end}
        repaired.append(dict(word))
    return repaired, changes


def _causality_reasons(
    hindi: Mapping[str, Any], alignment: Mapping[str, Any], margin: float
) -> list[str]:
    """English must not start before, or finish before, the Hindi speech."""
    hi_times = []
    for word in hindi.get("hi_words") or []:
        if isinstance(word, Mapping):
            start = _finite_number(word.get("start"))
            end = _finite_number(word.get("end"))
            if start is not None and end is not None:
                hi_times.append((start, end))
    if not hi_times:
        return ["missing_hindi_word_times"]
    en_words = alignment.get("words") or []
    en_first = _finite_number(en_words[0].get("start"))
    en_last = _finite_number(en_words[-1].get("end"))
    hi_first = min(start for start, _ in hi_times)
    hi_last = max(end for _, end in hi_times)
    reasons = []
    if en_first is None or en_first < hi_first:
        reasons.append("target_starts_before_source_speech")
    if en_last is None or en_last + 1e-9 < hi_last + margin:
        reasons.append("target_ends_before_source_speech")
    return reasons


def _word_texts(words: list[Any]) -> list[str] | None:
    if not all(isinstance(word, Mapping) and isinstance(word.get("word"), str) for word in words):
        return None
    return [word["word"].casefold() for word in words]


def _pair_record(
    record_id: str,
    hindi: Mapping[str, Any],
    metadata: Mapping[str, Any],
    alignment: Mapping[str, Any],
    part_a_revision: str,
    part_b_revision: str,
    synthesis: Mapping[str, Any],
) -> dict[str, Any]:
    sentence = hindi["sentences"][0]
    metadata_fields = (
        "original_file_name",
        "parent_file",
        "parent_duration",
        "duration",
        "total_added_s",
        "n_splices_planned",
        "n_splices_applied",
        "deferred_s",
        "seam_ratio",
        "flag",
    )
    return {
        "id": record_id,
        "part_a": {
            "record_id": record_id,
            "revision": part_a_revision,
            "audio": hindi["audio"],
            "duration": hindi["duration"],
            "hi_text": sentence["hi_text"],
            "en_text": sentence["en_text"],
            "source": hindi.get("source", {}),
        },
        "part_b": {
            "revision": part_b_revision,
            "file_name": alignment["file_name"],
            "duration": alignment["duration"],
            "en_text": alignment["en_text"],
            "words": alignment["words"],
            "alignment_status": alignment["status"],
            "metadata": {key: metadata[key] for key in metadata_fields if key in metadata},
        },
        "synthesis": dict(synthesis),
    }


def _synthesis_fields(config: Mapping[str, Any]) -> dict[str, Any]:
    bulbul = config.get("bulbul")
    if not isinstance(bulbul, Mapping):
        raise PairSelectionError("synthesis config is missing its 'bulbul' object")
    fields = {
        "model": bulbul.get("model"),
        "voice": bulbul.get("speaker"),
        "language_code": bulbul.get("language_code"),
        "speech_sample_rate": bulbul.get("speech_sample_rate"),
        "pace": bulbul.get("pace"),
        "temperature": bulbul.get("temperature"),
    }
    expected = {
        "model": "bulbul:v3",
        "voice": "shubh",
        "language_code": "en-IN",
        "speech_sample_rate": 24_000,
    }
    for key, value in expected.items():
        if fields[key] != value:
            raise PairSelectionError(
                f"synthesis config {key} must be {value!r}, got {fields[key]!r}"
            )
    for key in ("pace", "temperature"):
        value = _finite_number(fields[key])
        if value is None:
            raise PairSelectionError(f"synthesis config {key} must be finite numeric data")
        fields[key] = value
    return fields


def _read_jsonl_index(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            record = _decode_record(line, path, line_number)
            record_id = record.get("id")
            if not isinstance(record_id, str) or not record_id.strip():
                raise PairSelectionError(f"{path}:{line_number}: record has no nonempty id")
            if record_id in records:
                raise PairSelectionError(f"{path}:{line_number}: duplicate id {record_id!r}")
            records[record_id] = record
    if not records:
        raise PairSelectionError(f"JSONL contains no records: {path}")
    return records


def _read_shard_index(directory: Path, label: str) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    shards = sorted(directory.glob("*.jsonl"))
    for shard in shards:
        with shard.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                record = _decode_record(line, shard, line_number)
                record_id = record.get("id")
                if not isinstance(record_id, str) or not record_id.strip():
                    raise PairSelectionError(
                        f"{shard}:{line_number}: {label} record has no nonempty id"
                    )
                if record_id in records:
                    raise PairSelectionError(
                        f"{shard}:{line_number}: duplicate {label} id {record_id!r}"
                    )
                records[record_id] = record
    if not records:
        raise PairSelectionError(f"No {label} JSONL shards found in {directory}")
    return records


def _decode_record(line: str, path: Path, line_number: int) -> dict[str, Any]:
    try:
        record = json.loads(line)
    except json.JSONDecodeError as exc:
        raise PairSelectionError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
    if not isinstance(record, dict):
        raise PairSelectionError(f"{path}:{line_number}: record must be a JSON object")
    return record


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PairSelectionError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise PairSelectionError(f"expected a JSON object in {path}")
    return value


def _safe_repo_path(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip() or "://" in value:
        return False
    path = PurePosixPath(value.replace("\\", "/"))
    windows_path = PureWindowsPath(value)
    return (
        bool(path.parts)
        and path.as_posix() not in {"", "."}
        and not path.is_absolute()
        and not windows_path.is_absolute()
        and not windows_path.drive
        and all(part not in {"", ".", ".."} for part in path.parts)
    )


def _nonempty_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _same_finite_number(left: Any, right: Any) -> bool:
    a = _finite_number(left)
    b = _finite_number(right)
    return a is not None and b is not None and a == b


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_outputs(
    outputs: list[tuple[Path, bytes]],
    *,
    overwrite: bool,
) -> None:
    existing = [path for path, _ in outputs if path.exists()]
    if not overwrite and existing:
        raise FileExistsError(
            f"Refusing to overwrite generated selection outputs: {existing}; "
            "pass overwrite=True to replace them"
        )
    temp_paths: list[Path] = []
    try:
        for destination, content in outputs:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=f".{destination.name}.",
                suffix=".tmp",
                dir=destination.parent,
                delete=False,
            ) as stream:
                stream.write(content)
                temp_paths.append(Path(stream.name))
        for temporary_path, (destination, _) in zip(temp_paths, outputs, strict=True):
            os.replace(temporary_path, destination)
    finally:
        for path in temp_paths:
            if path.exists():
                path.unlink()
