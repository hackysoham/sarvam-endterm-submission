"""Cached, seeded augmented copies of the Hindi source Mimi codes.

The trainer never runs Mimi inside the training loop. Augmentation therefore
happens in ``prepare-tokens``: for every training pair, ``variants`` augmented
copies of the *Hindi* waveform are encoded and stored next to the clean entry.
Each epoch the trainer picks, per pair, either the clean codes (variant 0) or
one augmented copy, using a hash of ``(seed, epoch, pair_id)``. The English
target, its text stream and every timeline value are shared with the clean
entry and never change: the augmenter refuses timing-changing transforms, and
the augmented source must encode to exactly the clean source code shape.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

for _root in Path(__file__).resolve().parents:
    if (_root / "training_pair_construction").is_dir():
        sys.path.insert(0, str(_root))
        break
from training_pair_construction import (
    DEFAULT_AUGMENT_CONFIG,
    DynamicAugmenter,
    augment_config_sha256,
    augmentation_rng,
)

AUGMENT_CACHE_VERSION = "hindi-source-augment-v1"


@dataclass(frozen=True)
class AugmentationSettings:
    enabled: bool
    variants: int
    seed: int
    config_sha256: str

    @property
    def identity(self) -> str:
        return f"{AUGMENT_CACHE_VERSION}:{self.seed}:{self.config_sha256}"


def augmentation_settings(config: Mapping[str, Any]) -> AugmentationSettings:
    section = config.get("data", {}).get("augmentation") or {}
    enabled = bool(section.get("enabled", False))
    variants = int(section.get("variants", 0)) if enabled else 0
    seed = int(section.get("seed", config.get("experiment", {}).get("seed", 0)))
    return AugmentationSettings(
        enabled=enabled and variants > 0,
        variants=variants,
        seed=seed,
        config_sha256=augment_config_sha256(DEFAULT_AUGMENT_CONFIG),
    )


def choose_variant(settings: AugmentationSettings, epoch: int, pair_id: str) -> int:
    """0 = clean; 1..variants = augmented copy. Uniform and order-independent."""
    if not settings.enabled:
        return 0
    digest = hashlib.sha256(
        f"{settings.seed}\0epoch{int(epoch)}\0{pair_id}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "little") % (settings.variants + 1)


def variant_path(cache_dir: Path, cache_key: str, variant: int, settings: AugmentationSettings) -> Path:
    tag = hashlib.sha256(settings.identity.encode("utf-8")).hexdigest()[:16]
    return Path(cache_dir) / "augmented" / f"{cache_key}.v{int(variant)}.{tag}.pt"


def load_variant(
    cache_dir: Path,
    cache_key: str,
    variant: int,
    settings: AugmentationSettings,
    expected_shape: tuple[int, ...],
) -> Tensor | None:
    path = variant_path(cache_dir, cache_key, variant, settings)
    if not path.is_file():
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # corrupt/partial file: treat as a miss
        return None
    codes = payload.get("source_codes") if isinstance(payload, dict) else None
    if not isinstance(codes, Tensor) or tuple(codes.shape) != tuple(expected_shape):
        return None
    if payload.get("identity") != settings.identity or payload.get("variant") != int(variant):
        return None
    return codes.to(dtype=torch.long)


def ensure_variants(
    *,
    pair: Any,
    clean_source_codes: Tensor,
    cache_key: str,
    cache_dir: Path,
    settings: AugmentationSettings,
    mimi: Any,
    encode: Any,
    load_wav: Any,
    frame_samples: int,
    sample_rate: int,
    device: torch.device,
    augmenter: DynamicAugmenter | None = None,
) -> tuple[int, int, list[list[str]]]:
    """Write any missing augmented variants; return (written, reused, applied)."""
    if not settings.enabled:
        return 0, 0, []
    augmenter = augmenter or DynamicAugmenter()
    if augmenter.sr != sample_rate:
        raise ValueError(f"augmenter runs at {augmenter.sr} Hz but data is {sample_rate} Hz")
    expected_shape = tuple(clean_source_codes.shape)
    total_samples = int(expected_shape[1]) * int(frame_samples)
    written = reused = 0
    applied_all: list[list[str]] = []
    source: np.ndarray | None = None
    for variant in range(1, settings.variants + 1):
        if load_variant(cache_dir, cache_key, variant, settings, expected_shape) is not None:
            reused += 1
            continue
        if source is None:
            source = load_wav(pair.source_audio, sample_rate=sample_rate).reshape(-1).cpu().numpy()
        augmented, _, applied = augmenter(source, augmentation_rng(settings.seed, pair.pair_id, variant))
        if augmented.shape != source.shape:
            raise ValueError(
                f"augmentation changed the source length for pair {pair.pair_id!r}; "
                "timing augmentations are not allowed"
            )
        waveform = torch.from_numpy(augmented).to(device).view(1, 1, -1)
        if waveform.shape[-1] > total_samples:
            raise ValueError(f"augmented source for {pair.pair_id!r} exceeds the cached timeline")
        waveform = F.pad(waveform, (0, total_samples - waveform.shape[-1]))
        with torch.inference_mode():
            codes = encode(mimi, waveform, name="source_augmented")
        codes = torch.as_tensor(codes)
        if codes.ndim == 3:
            codes = codes[0]
        codes = codes.to(dtype=torch.int16).cpu()
        if tuple(codes.shape) != expected_shape:
            raise ValueError(
                f"augmented source codes for {pair.pair_id!r} have shape {tuple(codes.shape)}, "
                f"expected {expected_shape}"
            )
        _atomic_save(
            variant_path(cache_dir, cache_key, variant, settings),
            {
                "source_codes": codes,
                "identity": settings.identity,
                "variant": int(variant),
                "pair_id": pair.pair_id,
                "applied": json.dumps(list(applied)),
            },
        )
        applied_all.append(list(applied))
        written += 1
    return written, reused, applied_all


def _atomic_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(handle)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
