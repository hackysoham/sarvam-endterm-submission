"""Configurable, local-only training-pair manifest validation."""

from .audio_validation import AudioValidationConfig, AudioValidationResult, inspect_audio
from .manifest import (
    FieldPaths,
    ManifestValidationReport,
    PairRecord,
    PathRoots,
    WordSpan,
    iter_pairs,
    validate_manifest,
)

__all__ = [
    "AudioValidationConfig",
    "AudioValidationResult",
    "FieldPaths",
    "ManifestValidationReport",
    "PairRecord",
    "PathRoots",
    "WordSpan",
    "inspect_audio",
    "iter_pairs",
    "validate_manifest",
]
