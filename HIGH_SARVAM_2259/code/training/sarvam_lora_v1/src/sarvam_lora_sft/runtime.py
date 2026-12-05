"""Reproducibility, device selection, and basic system profiling helpers."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import random
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, CPU Torch, and all CUDA generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    """Resolve auto/cuda/cpu and fail rather than silently falling back."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {requested!r} requested but CUDA is unavailable")
    return device


def resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    """Resolve supported precision with explicit hardware capability checks."""
    if name == "float32":
        return torch.float32
    if name == "float16":
        if device.type != "cuda":
            raise ValueError("float16 training is supported only on CUDA in this pipeline")
        return torch.float16
    if name == "bfloat16":
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise RuntimeError(f"CUDA device {device} does not report BF16 support")
        return torch.bfloat16
    raise ValueError(f"Unsupported precision {name!r}; expected float32, float16, or bfloat16")


def package_version(name: str) -> str | None:
    """Return an installed distribution version without importing the package."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def runtime_metadata(device: torch.device) -> dict[str, Any]:
    """Capture installed software and device provenance for a run record."""
    metadata: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "python_torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "device": str(device),
        "cpu_count": os.cpu_count(),
        "packages": {
            name: package_version(name)
            for name in (
                "hibiki-zero",
                "moshi",
                "torchaudio",
                "sentencepiece",
                "safetensors",
                "huggingface-hub",
                "soundfile",
                "numpy",
                "PyYAML",
            )
        },
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        metadata["gpu"] = {
            "name": props.name,
            "total_memory_bytes": props.total_memory,
            "compute_capability": f"{props.major}.{props.minor}",
        }
    return metadata


@dataclass
class StageTimer:
    """Wall-clock timer for profiling CPU stages and synchronized CUDA stages."""

    device: torch.device
    start_time: float = 0.0

    def __enter__(self) -> "StageTimer":
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.elapsed_seconds = time.perf_counter() - self.start_time


def gpu_memory_bytes(device: torch.device) -> dict[str, int]:
    """Return allocated/reserved/peak bytes; zeros for non-CUDA devices."""
    if device.type != "cuda":
        return {
            "allocated": 0,
            "reserved": 0,
            "peak_allocated": 0,
            "peak_reserved": 0,
        }
    return {
        "allocated": torch.cuda.memory_allocated(device),
        "reserved": torch.cuda.memory_reserved(device),
        "peak_allocated": torch.cuda.max_memory_allocated(device),
        "peak_reserved": torch.cuda.max_memory_reserved(device),
    }
