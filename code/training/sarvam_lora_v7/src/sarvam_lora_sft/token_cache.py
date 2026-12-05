"""Safe, deterministic on-disk cache for already-encoded frozen Mimi codes.

This module deliberately does not load models, read source assets, or decide
how source and target streams should be aligned or packed. Callers provide
precomputed codes, true lengths, and durations.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor


_SCHEMA_VERSION = 4
_CODE_DTYPE = torch.int16
_CODE_MIN = 0
_CODE_MAX = torch.iinfo(_CODE_DTYPE).max
_INTEGER_DTYPES = tuple(
    dtype
    for dtype in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        getattr(torch, "uint16", None),
        getattr(torch, "uint32", None),
        getattr(torch, "uint64", None),
    )
    if dtype is not None
)


@dataclass(frozen=True)
class TokenCacheMetadata:
    """All inputs that define whether an encoded-token cache entry is reusable.

    Both audio hashes and the Part-A manifest hash must be 64-character
    SHA-256 hex digests. The preprocessing mapping must contain JSON-compatible
    values. ``code_version`` versions the cached-code meaning/encoding
    contract independently of the sidecar schema. Pair IDs and target text
    and timing hashes are also part of the canonical cache identity.
    """

    pair_id: str
    part_a_id: str
    source_audio_sha256: str
    target_audio_sha256: str
    part_a_manifest_sha256: str
    target_text_sha256: str
    target_word_timing_sha256: str
    base_checkpoint_revision: str
    mimi_checkpoint_revision: str
    tokenizer_revision: str
    preprocessing_config: Mapping[str, Any]
    codebook_count: int
    frame_rate: float
    code_version: str

    def canonical_dict(self) -> dict[str, Any]:
        return _metadata_dict(self)

    def canonical_json(self) -> str:
        return _canonical_json(self.canonical_dict())

    @property
    def cache_key(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TokenCacheEntry:
    """Cache payload with code tensors returned as ``torch.long``."""

    source_codes: Tensor
    target_codes: Tensor
    source_lengths: Tensor
    target_lengths: Tensor
    durations: Tensor
    text_tokens: Tensor | None
    text_frame_indices: Tensor | None
    target_word_times: Tensor | None
    target_word_layout: Tensor | None
    metadata: TokenCacheMetadata
    cache_key: str


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"cache metadata must be finite JSON data: {exc}") from exc


def _validate_digest(name: str, value: Any) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{name} must be a 64-character SHA-256 hex digest")
    normalized = value.lower()
    if any(character not in "0123456789abcdef" for character in normalized):
        raise ValueError(f"{name} must be a 64-character SHA-256 hex digest")
    return normalized


def _metadata_dict(metadata: TokenCacheMetadata | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(metadata, TokenCacheMetadata):
        values = {
            "pair_id": metadata.pair_id,
            "part_a_id": metadata.part_a_id,
            "source_audio_sha256": metadata.source_audio_sha256,
            "target_audio_sha256": metadata.target_audio_sha256,
            "part_a_manifest_sha256": metadata.part_a_manifest_sha256,
            "target_text_sha256": metadata.target_text_sha256,
            "target_word_timing_sha256": metadata.target_word_timing_sha256,
            "base_checkpoint_revision": metadata.base_checkpoint_revision,
            "mimi_checkpoint_revision": metadata.mimi_checkpoint_revision,
            "tokenizer_revision": metadata.tokenizer_revision,
            "preprocessing_config": metadata.preprocessing_config,
            "codebook_count": metadata.codebook_count,
            "frame_rate": metadata.frame_rate,
            "code_version": metadata.code_version,
        }
    elif isinstance(metadata, Mapping):
        values = dict(metadata)
        expected = {
            "pair_id",
            "part_a_id",
            "source_audio_sha256",
            "target_audio_sha256",
            "part_a_manifest_sha256",
            "target_text_sha256",
            "target_word_timing_sha256",
            "base_checkpoint_revision",
            "mimi_checkpoint_revision",
            "tokenizer_revision",
            "preprocessing_config",
            "codebook_count",
            "frame_rate",
            "code_version",
        }
        missing = expected.difference(values)
        extra = set(values).difference(expected)
        if missing or extra:
            raise ValueError(
                f"metadata fields mismatch (missing={sorted(missing)}, "
                f"unexpected={sorted(extra)})"
            )
    else:
        raise TypeError("metadata must be TokenCacheMetadata or a mapping")

    for field in ("pair_id", "part_a_id"):
        if not isinstance(values[field], str) or not values[field]:
            raise ValueError(f"{field} must be a non-empty string")

    digests = {
        name: _validate_digest(name, values[name])
        for name in (
            "source_audio_sha256",
            "target_audio_sha256",
            "part_a_manifest_sha256",
            "target_text_sha256",
            "target_word_timing_sha256",
        )
    }
    for field in (
        "base_checkpoint_revision",
        "mimi_checkpoint_revision",
        "tokenizer_revision",
        "code_version",
    ):
        if not isinstance(values[field], str) or not values[field]:
            raise ValueError(f"{field} must be a non-empty string")

    preprocessing = values["preprocessing_config"]
    if not isinstance(preprocessing, Mapping):
        raise ValueError("preprocessing_config must be a JSON object")
    if any(not isinstance(key, str) for key in preprocessing):
        raise ValueError("preprocessing_config keys must be strings")

    codebook_count = values["codebook_count"]
    if isinstance(codebook_count, bool) or not isinstance(codebook_count, int):
        raise ValueError("codebook_count must be a positive integer")
    if codebook_count < 1:
        raise ValueError("codebook_count must be a positive integer")

    frame_rate = values["frame_rate"]
    if isinstance(frame_rate, bool) or not isinstance(frame_rate, (int, float)):
        raise ValueError("frame_rate must be a finite positive number")
    frame_rate = float(frame_rate)
    if not math.isfinite(frame_rate) or frame_rate <= 0:
        raise ValueError("frame_rate must be a finite positive number")

    normalized = {
        "pair_id": values["pair_id"],
        "part_a_id": values["part_a_id"],
        **digests,
        "base_checkpoint_revision": values["base_checkpoint_revision"],
        "mimi_checkpoint_revision": values["mimi_checkpoint_revision"],
        "tokenizer_revision": values["tokenizer_revision"],
        "preprocessing_config": preprocessing,
        "codebook_count": codebook_count,
        "frame_rate": frame_rate,
        "code_version": values["code_version"],
    }
    # Validate recursively and normalize tuples/etc. to their JSON form.
    return json.loads(_canonical_json(normalized))


def cache_key_for(metadata: TokenCacheMetadata | Mapping[str, Any]) -> str:
    """Return the SHA-256 key for canonical cache metadata."""
    normalized = _metadata_dict(metadata)
    return hashlib.sha256(_canonical_json(normalized).encode("utf-8")).hexdigest()


def _normalize_codes(name: str, codes: Tensor, codebook_count: int) -> Tensor:
    if not isinstance(codes, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if codes.dtype not in _INTEGER_DTYPES:
        raise TypeError(f"{name} must have an integer dtype; got {codes.dtype}")
    if codes.ndim < 2 or codes.shape[-2] != codebook_count:
        raise ValueError(
            f"{name} must have codebook dimension {codebook_count} at axis -2; "
            f"got shape {tuple(codes.shape)}"
        )
    codes_long = codes.detach().to(device="cpu", dtype=torch.int64)
    if codes_long.numel():
        minimum = int(codes_long.min().item())
        maximum = int(codes_long.max().item())
        if minimum < _CODE_MIN or maximum > _CODE_MAX:
            raise ValueError(
                f"{name} IDs must fit the non-negative int16 range "
                f"[{_CODE_MIN}, {_CODE_MAX}]; got [{minimum}, {maximum}]"
            )
    return codes_long.to(dtype=_CODE_DTYPE).contiguous()


def _normalize_lengths(name: str, lengths: Tensor | Sequence[int] | int) -> Tensor:
    try:
        tensor = torch.as_tensor(lengths)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise TypeError(f"{name} must contain integer lengths") from exc
    if tensor.dtype not in _INTEGER_DTYPES:
        raise TypeError(f"{name} must have an integer dtype; got {tensor.dtype}")
    tensor = tensor.detach().to(device="cpu", dtype=torch.int64)
    if tensor.numel() and torch.any(tensor < 0):
        raise ValueError(f"{name} must be non-negative")
    return tensor.contiguous()


def _normalize_durations(
    durations: Tensor | Sequence[float] | float,
) -> Tensor:
    try:
        tensor = torch.as_tensor(durations)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise TypeError("durations must contain numeric values") from exc
    if tensor.dtype == torch.bool or tensor.is_complex():
        raise TypeError("durations must contain real numeric values")
    tensor = tensor.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(tensor).all():
        raise ValueError("durations must be finite")
    if torch.any(tensor < 0):
        raise ValueError("durations must be non-negative")
    return tensor.contiguous()


def _normalize_integer_vector(name: str, values: Tensor | None) -> Tensor | None:
    if values is None:
        return None
    if not isinstance(values, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if values.ndim != 1:
        raise ValueError(f"{name} must be a 1-D integer tensor")
    if values.dtype not in _INTEGER_DTYPES:
        raise TypeError(f"{name} must have an integer dtype; got {values.dtype}")
    normalized = values.detach().to(device="cpu", dtype=torch.int64)
    if normalized.numel() and torch.any(normalized < 0):
        raise ValueError(f"{name} values must be non-negative")
    return normalized.contiguous()


def _normalize_word_times(values: Tensor | None) -> Tensor | None:
    if values is None:
        return None
    if not isinstance(values, Tensor):
        raise TypeError("target_word_times must be a torch.Tensor")
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("target_word_times must have shape [N, 2]")
    if not values.is_floating_point():
        raise TypeError("target_word_times must have a floating-point dtype")
    normalized = values.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(normalized).all():
        raise ValueError("target_word_times must be finite")
    if torch.any(normalized < 0):
        raise ValueError("target_word_times must be non-negative")
    if normalized.shape[0] and torch.any(normalized[:, 1] < normalized[:, 0]):
        raise ValueError("target_word_times end times must be >= start times")
    return normalized.contiguous()


def _normalize_word_layout(values: Tensor | None) -> Tensor | None:
    if values is None:
        return None
    if not isinstance(values, Tensor):
        raise TypeError("target_word_layout must be a torch.Tensor")
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("target_word_layout must have shape [N, 2]")
    if values.dtype not in _INTEGER_DTYPES:
        raise TypeError("target_word_layout must have an integer dtype")
    normalized = values.detach().to(device="cpu", dtype=torch.int64)
    if torch.any(normalized < 0):
        raise ValueError("target_word_layout values must be non-negative")
    if normalized.shape[0] and torch.any(normalized[:, 1] < 1):
        raise ValueError("target_word_layout piece counts must be positive")
    return normalized.contiguous()


def _cache_paths(
    cache_dir: str | os.PathLike[str], cache_key: str
) -> tuple[Path, Path]:
    root = Path(cache_dir)
    return root / f"{cache_key}.safetensors", root / f"{cache_key}.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _temporary_path(directory: Path, prefix: str) -> tuple[int, Path]:
    descriptor, name = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=directory)
    return descriptor, Path(name)


def save_token_cache(
    cache_dir: str | os.PathLike[str],
    metadata: TokenCacheMetadata | Mapping[str, Any],
    *,
    source_codes: Tensor,
    target_codes: Tensor,
    source_lengths: Tensor | Sequence[int] | int,
    target_lengths: Tensor | Sequence[int] | int,
    durations: Tensor | Sequence[float] | float,
    text_tokens: Tensor | None = None,
    text_frame_indices: Tensor | None = None,
    target_word_times: Tensor | None = None,
    target_word_layout: Tensor | None = None,
) -> Path:
    """Atomically cache caller-provided, already-encoded token tensors.

    Code IDs are checked for integer dtype and int16 representability before
    conversion. Optional text IDs/frame indices must be supplied together.
    Optional target word times use ``[N, 2]`` start/end pairs. The payload is
    stored with safetensors; metadata is JSON. Returns the path to the
    committed safetensors payload.
    """
    normalized_metadata = _metadata_dict(metadata)
    metadata_json = _canonical_json(normalized_metadata)
    cache_key = hashlib.sha256(metadata_json.encode("utf-8")).hexdigest()
    codebook_count = normalized_metadata["codebook_count"]

    tensors = {
        "source_codes": _normalize_codes("source_codes", source_codes, codebook_count),
        "target_codes": _normalize_codes("target_codes", target_codes, codebook_count),
        "source_lengths": _normalize_lengths("source_lengths", source_lengths),
        "target_lengths": _normalize_lengths("target_lengths", target_lengths),
        "durations": _normalize_durations(durations),
    }
    normalized_text_tokens = _normalize_integer_vector("text_tokens", text_tokens)
    normalized_frame_indices = _normalize_integer_vector(
        "text_frame_indices", text_frame_indices
    )
    if (normalized_text_tokens is None) != (normalized_frame_indices is None):
        raise ValueError(
            "text_tokens and text_frame_indices must either both be provided or both be None"
        )
    if (
        normalized_text_tokens is not None
        and normalized_frame_indices is not None
        and normalized_text_tokens.shape != normalized_frame_indices.shape
    ):
        raise ValueError(
            "text_tokens and text_frame_indices must have the same length"
        )
    if normalized_text_tokens is not None:
        tensors["text_tokens"] = normalized_text_tokens
        tensors["text_frame_indices"] = normalized_frame_indices
    normalized_word_times = _normalize_word_times(target_word_times)
    if normalized_word_times is not None:
        tensors["target_word_times"] = normalized_word_times
    normalized_word_layout = _normalize_word_layout(target_word_layout)
    if normalized_word_layout is not None:
        tensors["target_word_layout"] = normalized_word_layout

    try:
        from safetensors.torch import save_file
    except ImportError as exc:
        raise RuntimeError(
            "safetensors is required to write token cache entries"
        ) from exc

    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    payload_path, json_path = _cache_paths(root, cache_key)

    descriptor, temporary_payload = _temporary_path(root, f".{cache_key}.payload.")
    os.close(descriptor)
    # Safetensors' Rust writer creates the destination exclusively on Windows.
    # mkstemp reserves a unique path; remove that empty reservation before the
    # writer opens it, while retaining the unguessable temporary filename.
    temporary_payload.unlink(missing_ok=True)
    temporary_json: Path | None = None
    try:
        save_file(tensors, str(temporary_payload))
        payload_hash = _sha256_file(temporary_payload)
        descriptor, temporary_json = _temporary_path(root, f".{cache_key}.metadata.")
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as file:
            json.dump(
                {
                    "schema_version": _SCHEMA_VERSION,
                    "cache_key": cache_key,
                    "metadata": normalized_metadata,
                    "payload_sha256": payload_hash,
                },
                file,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())

        # The JSON sidecar is committed last and verifies the payload digest,
        # so interrupted writes or racing writers become cache misses.
        os.replace(temporary_payload, payload_path)
        os.replace(temporary_json, json_path)
    finally:
        for temporary in (temporary_payload, temporary_json):
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

    return payload_path


def load_token_cache(
    cache_dir: str | os.PathLike[str],
    metadata: TokenCacheMetadata | Mapping[str, Any],
) -> TokenCacheEntry | None:
    """Load a matching cache entry, or return ``None`` for a miss/stale entry."""
    normalized_metadata = _metadata_dict(metadata)
    expected_metadata_json = _canonical_json(normalized_metadata)
    cache_key = hashlib.sha256(expected_metadata_json.encode("utf-8")).hexdigest()
    payload_path, json_path = _cache_paths(cache_dir, cache_key)

    try:
        with json_path.open("r", encoding="utf-8") as file:
            sidecar = json.load(file)
        if (
            not isinstance(sidecar, dict)
            or sidecar.get("schema_version") != _SCHEMA_VERSION
            or sidecar.get("cache_key") != cache_key
            or _canonical_json(sidecar.get("metadata")) != expected_metadata_json
        ):
            return None
        if _sha256_file(payload_path) != sidecar.get("payload_sha256"):
            return None

        from safetensors.torch import load_file

        try:
            tensors = load_file(str(payload_path), device="cpu")
        except Exception:
            # The safetensors backend may expose its format-specific parse
            # errors as backend exceptions rather than OSError/ValueError.
            return None
        required_names = {
            "source_codes",
            "target_codes",
            "source_lengths",
            "target_lengths",
            "durations",
        }
        optional_names = {
            "text_tokens",
            "text_frame_indices",
            "target_word_times",
            "target_word_layout",
        }
        if not required_names.issubset(tensors) or not set(tensors).issubset(
            required_names | optional_names
        ):
            return None
        has_text_tokens = "text_tokens" in tensors
        has_frame_indices = "text_frame_indices" in tensors
        if has_text_tokens != has_frame_indices:
            return None
        if "target_word_times" in tensors:
            word_times = tensors["target_word_times"]
            if (
                word_times.dtype != torch.float64
                or word_times.ndim != 2
                or word_times.shape[1] != 2
                or not torch.isfinite(word_times).all()
                or torch.any(word_times < 0)
                or (word_times.shape[0] and torch.any(word_times[:, 1] < word_times[:, 0]))
            ):
                return None
        if "target_word_layout" in tensors:
            word_layout = tensors["target_word_layout"]
            if (
                word_layout.dtype != torch.int64
                or word_layout.ndim != 2
                or word_layout.shape[1] != 2
                or torch.any(word_layout < 0)
                or (word_layout.shape[0] and torch.any(word_layout[:, 1] < 1))
            ):
                return None
        if has_text_tokens:
            text_tokens = tensors["text_tokens"]
            frame_indices = tensors["text_frame_indices"]
            if (
                text_tokens.dtype != torch.int64
                or frame_indices.dtype != torch.int64
                or text_tokens.ndim != 1
                or frame_indices.ndim != 1
                or text_tokens.shape != frame_indices.shape
                or torch.any(text_tokens < 0)
                or torch.any(frame_indices < 0)
            ):
                return None

        codebook_count = normalized_metadata["codebook_count"]
        source_codes = tensors["source_codes"]
        target_codes = tensors["target_codes"]
        for name, codes in (
            ("source_codes", source_codes),
            ("target_codes", target_codes),
        ):
            if codes.dtype != _CODE_DTYPE or codes.ndim < 2:
                return None
            if codes.shape[-2] != codebook_count:
                return None
            if codes.numel() and (
                int(codes.min().item()) < _CODE_MIN
                or int(codes.max().item()) > _CODE_MAX
            ):
                return None

        source_lengths = tensors["source_lengths"]
        target_lengths = tensors["target_lengths"]
        durations = tensors["durations"]
        if source_lengths.dtype != torch.int64 or target_lengths.dtype != torch.int64:
            return None
        if durations.dtype != torch.float64 or not torch.isfinite(durations).all():
            return None
        if torch.any(source_lengths < 0) or torch.any(target_lengths < 0):
            return None
        if torch.any(durations < 0):
            return None

        return TokenCacheEntry(
            source_codes=source_codes.to(dtype=torch.long),
            target_codes=target_codes.to(dtype=torch.long),
            source_lengths=source_lengths,
            target_lengths=target_lengths,
            durations=durations,
            text_tokens=tensors.get("text_tokens"),
            text_frame_indices=tensors.get("text_frame_indices"),
            target_word_times=tensors.get("target_word_times"),
            target_word_layout=tensors.get("target_word_layout"),
            metadata=TokenCacheMetadata(**normalized_metadata),
            cache_key=cache_key,
        )
    except (
        FileNotFoundError,
        IsADirectoryError,
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        TypeError,
        ValueError,
        RuntimeError,
        ImportError,
    ):
        # Missing, stale, corrupt, or unreadable cache entries are misses. The
        # caller can regenerate them from its already-available encodings.
        return None
