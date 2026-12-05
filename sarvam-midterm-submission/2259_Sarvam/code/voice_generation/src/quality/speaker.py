"""Optional WavLM speaker-similarity verification check."""
from __future__ import annotations

from typing import Any

import numpy as np


_CACHED_EXTRACTOR = None
_CACHED_MODEL = None
_CACHED_DEVICE = None


def get_wavlm(device: str | None = None):
    """Retrieve or initialize cached WavLM model and feature extractor."""
    global _CACHED_EXTRACTOR, _CACHED_MODEL, _CACHED_DEVICE
    import torch
    from transformers import AutoFeatureExtractor, WavLMForXVector

    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    if _CACHED_MODEL is None or _CACHED_DEVICE != device:
        _CACHED_EXTRACTOR = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
        _CACHED_MODEL = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv")
        _CACHED_MODEL.to(device)
        _CACHED_MODEL.eval()
        _CACHED_DEVICE = device

    return _CACHED_EXTRACTOR, _CACHED_MODEL, _CACHED_DEVICE


_REF_EMBED_CACHE: dict[str, Any] = {}


def compute_embedding(
    audio: np.ndarray,
    sr: int = 24000,
    device: str | None = None,
) -> Any:
    """Extract WavLM speaker embedding tensor from an audio array."""
    import torch
    feature_extractor, model, dev = get_wavlm(device)
    if sr != 16000:
        from ..audio.convert import resample
        a = resample(audio, sr, 16000)
    else:
        a = audio

    inputs = feature_extractor(a, sampling_rate=16000, return_tensors="pt")
    inputs = {k: v.to(dev) for k, v in inputs.items()}
    with torch.inference_mode():
        emb = model(**inputs).embeddings
    return emb


def check_speaker_similarity(
    audio1: np.ndarray,
    audio2: np.ndarray | None = None,
    sr: int = 24000,
    threshold: float | None = None,
    device: str | None = None,
    ref_path: str | None = None,
) -> tuple[bool, float]:
    """Compare speaker similarity using WavLM embeddings if threshold is configured.
    
    If threshold is None, the check is skipped and returns (True, 1.0).
    Can compare against an in-memory array `audio2` or a cached reference audio path `ref_path`.
    """
    if threshold is None or threshold <= 0.0:
        return True, 1.0

    import torch

    _, _, dev = get_wavlm(device)
    emb1 = compute_embedding(audio1, sr=sr, device=dev)

    if ref_path is not None:
        if ref_path not in _REF_EMBED_CACHE:
            if audio2 is not None:
                _REF_EMBED_CACHE[ref_path] = compute_embedding(audio2, sr=sr, device=dev)
            else:
                from ..audio.convert import read_audio
                y_ref, s_ref = read_audio(ref_path)
                _REF_EMBED_CACHE[ref_path] = compute_embedding(y_ref, sr=s_ref, device=dev)
        emb2 = _REF_EMBED_CACHE[ref_path]
    elif audio2 is not None:
        emb2 = compute_embedding(audio2, sr=sr, device=dev)
    else:
        return True, 1.0

    sim = torch.cosine_similarity(emb1, emb2).item()
    keep = sim >= threshold
    return keep, float(sim)
