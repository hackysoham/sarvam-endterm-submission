"""Local training, token preparation, inspection, and opt-in artifact upload."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from collections import Counter
import copy
import dataclasses
from datetime import datetime, timezone
import hashlib
import json
import math
import numbers
import os
from functools import lru_cache
from pathlib import Path
import platform
import random
import shutil
import subprocess
import time
from typing import Any, Mapping
from uuid import uuid4

import torch
from torch import Tensor
import torch.nn.functional as F

from . import oversample, target_groups, token_cache
from .critical_tokens import (
    CriticalWeighting,
    frame_tags,
    frame_weights,
    load_entity_tags,
    pad_to,
    weighting_from_config,
)
from .augment_cache import (
    augmentation_settings,
    choose_variant,
    ensure_variants,
    load_variant,
)
from .tracking import Tracker, plot_loss_curves, step_metrics, validation_metrics
from .data import (
    iter_training_pairs,
    load_mono_float32_wav,
    load_source_waveform,
    load_target_waveform,
    manifest_summary,
    sha256_file,
    validate_training_manifest,
)
from .modeling import (
    LoadedHibiki,
    describe_lora_modules,
    load_adapter_state_dict,
    load_hibiki_zero_model,
)
from .runtime import (
    StageTimer,
    gpu_memory_bytes,
    resolve_device,
    resolve_dtype,
    runtime_metadata,
    seed_everything,
)
from .stream_builder import (
    StreamBuildError,
    AlignedWord,
    StreamBuilderConfig,
    TrainingStreams,
    build_pair_streams,
    build_streams,
    collate_streams,
    encode_mimi_offline,
    max_target_audio_delay_from_model_delays,
)
from .text_alignment import (
    TextAlignmentError,
    TextAlignment,
    TextAlignmentConfig,
    TimestampRounding,
    timed_word_ranges,
)
from .timeline import FrameClock


CODE_VERSION = "sarvam-training-orchestration-v4-cached-word-layout"


def _output_dir(config: Mapping[str, Any]) -> Path:
    return Path(config["checkpoint"]["output_dir"]).expanduser()


def _asset_overrides(config: Mapping[str, Any]) -> dict[str, str]:
    assets = config["assets"]
    missing_identity = [
        key
        for key in ("base_checkpoint_repo", "base_checkpoint_revision")
        if not isinstance(assets.get(key), str) or not assets[key].strip()
    ]
    if missing_identity:
        raise ValueError(
            "Configure non-empty assets.base_checkpoint_repo and "
            "assets.base_checkpoint_revision for the local base checkpoint"
        )
    names = {
        "moshi_weights": "base_checkpoint",
        "mimi_weights": "mimi_checkpoint",
        "tokenizer": "tokenizer",
        "config_path": "upstream_config",
    }
    missing_config = [key for key in names.values() if not assets.get(key)]
    if missing_config:
        raise ValueError(
            "Configure local asset path(s) in assets before model loading: "
            + ", ".join(missing_config)
        )
    result = {
        target: str(Path(assets[key]).expanduser())
        for target, key in names.items()
    }
    missing = [f"{key}={value}" for key, value in result.items() if not Path(value).is_file()]
    if missing:
        raise FileNotFoundError(
            "Required local Sarvam/Mimi/tokenizer assets are unavailable "
            "(network downloads are disabled): " + "; ".join(missing)
        )
    # Check exact file identity before passing weights into the loader. This
    # prevents an architecture-compatible but different checkpoint from being
    # mislabeled as the pinned private repo revision.
    _asset_revision_fingerprints(config)
    return result


def _load_model(config: Mapping[str, Any], device: torch.device) -> LoadedHibiki:
    from .modeling import HIBIKI_ZERO_SOURCE_COMMIT, SUPPORT_ASSETS_REVISION

    assets = config["assets"]
    if assets.get("expected_hibiki_revision") != HIBIKI_ZERO_SOURCE_COMMIT:
        raise ValueError(
            "assets.expected_hibiki_revision does not match the pinned loader source "
            f"({assets.get('expected_hibiki_revision')!r} != "
            f"{HIBIKI_ZERO_SOURCE_COMMIT!r})"
        )
    if assets.get("expected_support_assets_revision") != SUPPORT_ASSETS_REVISION:
        raise ValueError(
            "assets.expected_support_assets_revision does not match the pinned "
            f"support assets ({assets.get('expected_support_assets_revision')!r} != "
            f"{SUPPORT_ASSETS_REVISION!r})"
        )
    overrides = _asset_overrides(config)
    model_config = config["model"]
    dtype_name = str(model_config.get("dtype", "bfloat16"))
    dtype = resolve_dtype(dtype_name, device)
    trainable_dtype_name = str(config["lora"].get("trainable_dtype", "float32"))
    trainable_dtype = resolve_dtype(trainable_dtype_name, device)
    return load_hibiki_zero_model(
        local_overrides=overrides,
        base_checkpoint_repo=str(assets["base_checkpoint_repo"]),
        base_checkpoint_revision=str(assets["base_checkpoint_revision"]),
        device=str(device),
        dtype=dtype,
        lora_dtype=trainable_dtype,
        rank=int(config["lora"]["rank"]),
        scaling=float(config["lora"]["scaling"]),
    )


def _stream_config(config: Mapping[str, Any], lm: Any) -> StreamBuilderConfig:
    data = config["data"]
    configured_delays = lm.delays
    if isinstance(configured_delays, Tensor):
        configured_delays = configured_delays.detach().cpu().tolist()
    delays = []
    for value in configured_delays:
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise ValueError("loaded LM delays must be integer frame offsets")
        delays.append(int(value))
    delay = max_target_audio_delay_from_model_delays(tuple(delays))
    timeline = data.get("timeline", {})
    policy = timeline.get("text_eos_policy")
    if policy != "after_target_audio":
        raise ValueError(
            "data.timeline.text_eos_policy must explicitly be 'after_target_audio'"
        )
    expected = timeline.get("expected_max_target_audio_delay")
    if expected is not None and int(expected) != delay:
        raise ValueError(
            "Configured expected target-audio delay does not match loaded LM delays "
            f"({expected} != {delay})"
        )
    text_alignment = data.get("text_alignment", {})
    try:
        rounding = TimestampRounding(
            text_alignment.get("timestamp_rounding", "floor")
        )
        alignment_config = TextAlignmentConfig(
            frame_rate=float(data["frame_rate"]),
            rounding=rounding,
            pad_token_id=int(text_alignment.get("pad_token_id", 3)),
            epad_token_id=int(text_alignment.get("epad_token_id", 0)),
            shift_first_word_at_zero=bool(
                text_alignment.get("shift_first_word_at_zero", True)
            ),
            collision_policy=str(
                text_alignment.get("collision_policy", "shift_forward")
            ),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid data.text_alignment settings: {exc}") from exc
    return StreamBuilderConfig(
        text_eos_policy="after_target_audio",
        max_target_audio_delay=delay,
        text_alignment=alignment_config,
        clock=FrameClock(
            sample_rate=int(data["sample_rate"]),
            frame_rate=float(data["frame_rate"]),
            frame_samples=int(data["frame_samples"]),
        ),
    )


def _max_context_frames(
    config: Mapping[str, Any], loaded: LoadedHibiki | None = None
) -> int:
    value = config.get("model", {}).get("max_context_frames", 3000)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("model.max_context_frames must be a positive integer")
    if loaded is not None and loaded.asset_validation is not None:
        verified_context = loaded.asset_validation.stream_builder_config.get("context")
        if verified_context is not None and int(verified_context) != value:
            raise ValueError(
                "Configured model.max_context_frames does not match the loaded "
                f"Hibiki checkpoint context ({value} != {verified_context})"
            )
    return value


def _check_context_length(stream: TrainingStreams, maximum: int, pair_id: str) -> None:
    if stream.total_frames > maximum:
        raise ValueError(
            f"Pair {pair_id!r} requires {stream.total_frames} timeline frames, "
            f"exceeding model.max_context_frames={maximum}; refusing to truncate audio or tokens"
        )


def _pair_stream(
    pair: Any,
    loaded: LoadedHibiki,
    stream_config: StreamBuilderConfig,
    device: torch.device,
) -> TrainingStreams:
    clock = stream_config.clock
    source = load_source_waveform(pair, sample_rate=clock.sample_rate)
    target = load_target_waveform(pair, sample_rate=clock.sample_rate)
    source_duration = int(source.shape[-1]) / clock.sample_rate
    # The target waveform is passed in its entirety, including all leading and
    # trailing silence; no crop, trim, resample, or downmix occurs here.
    return build_pair_streams(
        target_text=pair.target_text,
        target_words=pair.target_words,
        target_waveform=target.to(device),
        source_waveform=source.to(device),
        source_valid_duration_seconds=source_duration,
        tokenizer=loaded.tokenizer,
        mimi=loaded.mimi,
        config=stream_config,
    )


def _autocast_context(device: torch.device, precision: str):
    if precision in ("fp16", "float16"):
        raise ValueError(
            "float16 precision is not supported by this pilot; use bf16 or float32"
        )
    if device.type in ("cuda", "cpu") and precision in ("bf16", "bfloat16"):
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return nullcontext()


def _loss_kwargs(loss_config: Mapping[str, Any]) -> dict[str, Any]:
    weights = loss_config.get("codebook_weights")
    return {
        "text_weight": float(loss_config.get("text_weight", 1.0)),
        "audio_weight": float(loss_config.get("audio_weight", 1.0)),
        "codebook_weights": weights,
        "text_padding_weight": loss_config.get("text_padding_weight"),
        "pad_token_id": tuple(int(i) for i in loss_config.get("text_padding_ids", [3])),
    }


def _content_kl_settings(loss_config: Mapping[str, Any]) -> tuple[float, float]:
    """(weight, temperature) of the v8 content-only KL to the base model; weight 0 = off."""
    section = dict(loss_config.get("content_kl") or {})
    if not section.get("enabled", False):
        return 0.0, 1.0
    weight = float(section.get("weight", 0.0))
    temperature = float(section.get("temperature", 1.0))
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("loss.content_kl.weight must be a finite, non-negative number")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("loss.content_kl.temperature must be positive")
    return weight, temperature


@contextmanager
def lora_disabled(lm: Any):
    """Run the frozen base model: every LoRA layer's ``scaling`` set to 0.

    Moshi's LoRALinear computes ``frozen_W(x) + lora_B(lora_A(x)) * scaling``, so
    scaling 0 is exactly the base weights. Restored on exit, even on error.
    """
    saved = []
    for module in lm.modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B") and hasattr(module, "scaling"):
            saved.append((module, module.scaling))
            module.scaling = 0.0
    if not saved:
        raise RuntimeError("lora_disabled: no LoRA layers found (content KL needs a LoRA model)")
    try:
        yield
    finally:
        for module, scaling in saved:
            module.scaling = scaling


def _reference_text_logits(lm: Any, tokens: Tensor, *, device: torch.device, precision: str) -> Tensor:
    """Base-model (LoRA scaling 0) text logits for the content KL.

    Must run in its OWN autocast block: autocast caches the bf16 casts of the fp32
    LoRA weights for the whole block, and casts made under no_grad carry no grad_fn,
    so sharing the block with the training forward silently cuts every LoRA gradient.
    Leaving the block clears the cache.
    """
    with torch.no_grad(), lora_disabled(lm), _autocast_context(device, precision):
        return lm(tokens).text_logits.detach()


def _forward_loss(
    lm: Any,
    batch: Any,
    *,
    device: torch.device,
    precision: str,
    loss_config: Mapping[str, Any],
    backward_divisor: float | None = None,
    text_token_weights: Tensor | None = None,
    text_critical_mask: Tensor | None = None,
):
    tokens = batch.tokens.to(device=device, dtype=torch.long)
    kl_weight, kl_temperature = _content_kl_settings(loss_config)
    reference_text_logits = None
    if kl_weight > 0 and backward_divisor is not None:   # training steps only
        reference_text_logits = _reference_text_logits(lm, tokens, device=device, precision=precision)
    with _autocast_context(device, precision):
        output = lm(tokens)
        from .losses import compute_training_loss

        result = compute_training_loss(
            output,
            tokens,
            structural_mask=batch.structural_mask.to(device),
            text_token_weights=(
                text_token_weights.to(device) if text_token_weights is not None else None
            ),
            text_critical_mask=(
                text_critical_mask.to(device) if text_critical_mask is not None else None
            ),
            reference_text_logits=reference_text_logits,
            content_kl_weight=kl_weight if reference_text_logits is not None else 0.0,
            content_kl_temperature=kl_temperature,
            **_loss_kwargs(loss_config),
        )
        if backward_divisor is not None:
            (result.total / backward_divisor).backward()
        return result


def _learning_rate_lambda(
    warmup_steps: int,
    schedule: str = "constant",
    total_steps: int | None = None,
    min_lr_ratio: float = 0.0,
):
    """Linear warmup, then constant or cosine decay to ``min_lr_ratio``."""
    if schedule not in ("constant", "cosine"):
        raise ValueError("training.lr_schedule must be 'constant' or 'cosine'")
    warmup = max(0, int(warmup_steps))

    def factor(step: int) -> float:
        if warmup > 0 and step < warmup:
            return min(1.0, max(1, step + 1) / warmup)
        if schedule == "cosine" and total_steps:
            span = max(1, int(total_steps) - warmup)
            progress = min(1.0, max(0.0, (step - warmup) / span))
            return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
        return 1.0

    return factor


def _make_optimizer_and_scheduler(
    loaded: LoadedHibiki, config: Mapping[str, Any], max_steps: int
):
    training = config["training"]
    parameters = []
    invalid_trainables = []
    for name, parameter in loaded.lm.named_parameters():
        if not parameter.requires_grad:
            continue
        if not name.endswith(("lora_A.weight", "lora_B.weight")):
            invalid_trainables.append(f"{name} (not a LoRA A/B weight)")
        elif parameter.dtype != torch.float32:
            invalid_trainables.append(f"{name} (dtype {parameter.dtype}, expected torch.float32)")
        else:
            parameters.append(parameter)
    if invalid_trainables:
        raise ValueError(
            "Optimizer parameters must be FP32 native LoRA A/B weights; "
            "configure lora.trainable_dtype: float32. Invalid: "
            + ", ".join(invalid_trainables[:10])
        )
    if not parameters:
        raise ValueError("No trainable LM adapter parameters were found")
    betas = tuple(float(b) for b in training.get("adam_betas", (0.9, 0.999)))
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(training["learning_rate"]),
        weight_decay=float(training.get("weight_decay", 0.0)),
        betas=betas,
        eps=float(training.get("adam_eps", 1e-8)),
    )
    schedule = str(training.get("lr_schedule", "constant"))
    if schedule == "onecycle":
        # Kyutai moshi-finetune: OneCycleLR(max_lr=lr, total_steps=max_steps,
        # pct_start=pct_start) with PyTorch defaults (cosine, start at lr/25,
        # end near 0).
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=float(training["learning_rate"]),
            total_steps=int(max_steps),
            pct_start=float(training.get("pct_start", 0.05)),
        )
    else:
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            _learning_rate_lambda(
                int(training.get("warmup_steps", 0)),
                schedule,
                int(max_steps),
                float(training.get("min_lr_ratio", 0.0)),
            ),
        )
    return optimizer, scheduler


def _read_resume(
    resume: str | Path,
    loaded: LoadedHibiki,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    device: torch.device,
    expected_run_metadata: Mapping[str, Any],
) -> dict[str, Any]:
    from .checkpoint import load_training_state, resolve_checkpoint

    root = resolve_checkpoint(resume)
    metadata_path = root / "metadata.json"
    try:
        checkpoint_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read resume metadata at {metadata_path}: {exc}") from exc
    saved_run = checkpoint_metadata.get("run_metadata")
    if not isinstance(saved_run, Mapping):
        raise ValueError("Resume checkpoint has no run provenance metadata")
    for section, fields in (
        ("model", ("base_checkpoint_repo", "base_checkpoint_revision",
                   "mimi_checkpoint_revision", "tokenizer_revision", "asset_sha256")),
        ("data", ("training_manifest_sha256", "part_a_manifest_sha256",
                  "part_a_revision")),
    ):
        saved_section = saved_run.get(section)
        expected_section = expected_run_metadata.get(section)
        if not isinstance(saved_section, Mapping) or not isinstance(
            expected_section, Mapping
        ):
            raise ValueError(f"Resume provenance is missing section {section!r}")
        for field in fields:
            if saved_section.get(field) != expected_section.get(field):
                raise ValueError(
                    f"Resume {section}.{field} differs from the current run; "
                    "refusing to combine adapters/optimizer state across inputs"
                )
    try:
        from safetensors.torch import load_file
    except ImportError as exc:
        raise RuntimeError("safetensors is required to resume adapter checkpoints") from exc
    adapter = load_file(str(root / "adapter.safetensors"), device=str(device))
    load_adapter_state_dict(loaded.lm, adapter, strict=True)
    state = load_training_state(
        root, optimizer=optimizer, scheduler=scheduler, map_location=device
    )
    return state


def _load_init_adapter(path: str | Path, loaded: LoadedHibiki, device: torch.device) -> dict[str, Any]:
    """Load LoRA weights only from a checkpoint dir / latest.txt / adapter.safetensors."""
    from .checkpoint import resolve_checkpoint

    path = Path(path).expanduser()
    file = path if path.suffix == ".safetensors" else resolve_checkpoint(path) / "adapter.safetensors"
    if not file.is_file():
        raise FileNotFoundError(f"checkpoint.init_adapter: no adapter weights at {file}")
    from safetensors.torch import load_file

    load_adapter_state_dict(loaded.lm, load_file(str(file), device=str(device)), strict=True)
    return {"path": str(file), "sha256": sha256_file(file)}


def _save(
    config: Mapping[str, Any],
    loaded: LoadedHibiki,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    trainer_state: dict[str, Any],
    device: torch.device,
    run_metadata: Mapping[str, Any],
) -> Path:
    from .checkpoint import save_checkpoint

    return save_checkpoint(
        output_dir=_output_dir(config),
        model=loaded.lm,
        optimizer=optimizer,
        scheduler=scheduler,
        resolved_config=dict(config),
        trainer_state=trainer_state,
        metadata={
            "experiment": config["experiment"].get("name"),
            "base_checkpoint_repo": config["assets"].get("base_checkpoint_repo"),
            "base_checkpoint_revision": config["assets"].get("base_checkpoint_revision"),
            "runtime": runtime_metadata(device),
            "run_metadata": dict(run_metadata),
        },
    )


def _prune_checkpoints(
    config: Mapping[str, Any], *, protect_steps: set[int]
) -> list[str]:
    """Delete all but the newest ``checkpoint.keep_last`` step directories.

    Steps in ``protect_steps`` (the best-validation step) are always kept. With
    ``keep_last`` unset every checkpoint is kept, as before.
    """
    keep_last = config.get("checkpoint", {}).get("keep_last")
    if not keep_last:
        return []
    root = _output_dir(config) / "checkpoints"
    steps = sorted(path for path in root.glob("step_*") if path.is_dir())
    protected = {f"step_{step:08d}" for step in protect_steps}
    removed = []
    for path in steps[: max(0, len(steps) - int(keep_last))]:
        if path.name in protected:
            continue
        shutil.rmtree(path, ignore_errors=True)
        removed.append(path.name)
    return removed


def _git_provenance() -> dict[str, Any]:
    code_root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(
            ["git", "-C", str(code_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(code_root), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        return {"commit": commit, "dirty": bool(status.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _run_metadata(
    config: Mapping[str, Any],
    loaded: LoadedHibiki,
    device: torch.device,
    pairs: list[Any],
    cache_metadata: Mapping[str, token_cache.TokenCacheMetadata],
    cache_hits: int,
    cache_misses: int,
    asset_fingerprints: Mapping[str, str],
    run_id: str,
) -> dict[str, Any]:
    assets = config["assets"]
    asset_paths = {
        "base_checkpoint": assets.get("base_checkpoint"),
        "upstream_config": assets.get("upstream_config"),
        "mimi_checkpoint": assets.get("mimi_checkpoint"),
        "tokenizer": assets.get("tokenizer"),
    }
    asset_hashes = {
        "base_checkpoint": asset_fingerprints["base_checkpoint"],
        "upstream_config": asset_fingerprints["upstream_config"],
        "mimi_checkpoint": asset_fingerprints["mimi_checkpoint"],
        "tokenizer": asset_fingerprints["tokenizer"],
    }
    parameters = [
        {
            "name": name,
            "shape": list(parameter.shape),
            "numel": int(parameter.numel()),
        }
        for name, parameter in loaded.lm.named_parameters()
        if parameter.requires_grad
    ]
    total_trainable = sum(item["numel"] for item in parameters)
    pair_hashes = {
        pair.pair_id: {
            "source_audio_sha256": cache_metadata[pair.pair_id].source_audio_sha256,
            "target_audio_sha256": cache_metadata[pair.pair_id].target_audio_sha256,
        }
        for pair in pairs
    }
    try:
        lora_modules = describe_lora_modules(loaded.lm)
    except ValueError:
        if loaded.asset_validation is not None:
            raise
        # Injected unit-test models need not instantiate Moshi wrappers; real
        # checkpoint loads carry asset_validation and must report them.
        lora_modules = []
    result = {
        "experiment": config["experiment"].get("name"),
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git": _git_provenance(),
        "data": {
            "training_manifest_sha256": sha256_file(config["data"]["training_manifest"]),
            "part_a_manifest_sha256": (
                next(iter(cache_metadata.values())).part_a_manifest_sha256
                if cache_metadata
                else sha256_file(config["data"]["part_a_manifest"])
            ),
            "part_a_revision": config["data"].get("part_a_revision"),
            "pair_audio_sha256": pair_hashes,
        },
        "model": {
            "base_checkpoint_repo": assets.get("base_checkpoint_repo"),
            "base_checkpoint_revision": assets.get("base_checkpoint_revision"),
            "mimi_checkpoint_revision": assets.get("mimi_checkpoint_revision")
            or assets.get("expected_support_assets_revision"),
            "tokenizer_revision": assets.get("tokenizer_revision")
            or assets.get("expected_support_assets_revision"),
            "asset_paths": asset_paths,
            "asset_sha256": asset_hashes,
            "device": str(device),
            "dtype": config["model"].get("dtype"),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            **runtime_metadata(device),
        },
        "trainable_inventory": {
            "parameter_count": total_trainable,
            "parameters": parameters,
            "modules": [
                {
                    "name": item.name,
                    "in_features": item.in_features,
                    "out_features": item.out_features,
                    "rank": item.rank,
                    "scaling": item.scaling,
                }
                for item in lora_modules
            ],
        },
        "token_cache": {
            "hits": cache_hits,
            "misses": cache_misses,
            "entries_used": len(pairs),
        },
    }
    output = _output_dir(config) / "run_metadata.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    return result


def _append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


_ENTITY_TAG_CACHE: dict[str, dict[str, dict[int, str]]] = {}


def _entity_tags(loss_config: Mapping[str, Any]) -> dict[str, dict[int, str]]:
    """Entity word tags (only when beta_entity > 0), loaded once per file."""
    section = (loss_config or {}).get("critical_token_weighting") or {}
    path = section.get("entity_tags_file")
    if not path or not float(section.get("beta_entity", 0) or 0) > 0:
        return {}
    if path not in _ENTITY_TAG_CACHE:
        _ENTITY_TAG_CACHE[path] = load_entity_tags(path)
    return _ENTITY_TAG_CACHE[path]


def _text_weight_batch(
    streams: list[TrainingStreams],
    weighting: CriticalWeighting,
    entity_words: list[Mapping[int, str] | None] | None = None,
) -> tuple[Tensor | None, Tensor]:
    """Per-frame text weights (None when weighting is off) and critical mask."""
    length = max(stream.total_frames for stream in streams)
    entity_words = entity_words or [None] * len(streams)
    tags = [
        frame_tags(stream.aligned_words, stream.total_frames, entities)
        for stream, entities in zip(streams, entity_words)
    ]
    mask = pad_to([tag > 0 for tag in tags], length, False)
    if not weighting.enabled:
        return None, mask
    weights = pad_to([frame_weights(tag, weighting) for tag in tags], length, 1.0)
    return weights, mask


def _mean_optional(values: list[Any]) -> float | None:
    present = [float(value.detach().float().cpu()) for value in values if value is not None]
    return sum(present) / len(present) if present else None


SKIPPED_PAIRS_FILE = "skipped_pairs.json"


def _read_skipped(cache_dir: Path) -> dict[str, str]:
    path = Path(cache_dir) / SKIPPED_PAIRS_FILE
    if not path.is_file():
        return {}
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _write_skipped(cache_dir: Path, skipped: Mapping[str, str]) -> None:
    path = Path(cache_dir) / SKIPPED_PAIRS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(sorted(skipped.items())), indent=2) + "\n", encoding="utf-8")


def _validation_section(config: Mapping[str, Any]) -> dict[str, Any]:
    return dict(config.get("validation") or {})


def _split_validation(
    config: Mapping[str, Any], pairs: list[Any], *, limited: bool
) -> tuple[list[Any], list[Any]]:
    """Return (train_pairs, validation_pairs).

    ``validation.manifest`` (same schema as the training manifest) is used when
    set and its IDs are removed from training. Otherwise
    ``validation.holdout_pairs`` pairs are held out of the training manifest by
    a seeded SHA-256 rank, so the split is reproducible and order-independent.
    """
    section = _validation_section(config)
    if not section.get("enabled", False):
        return list(pairs), []
    manifest = section.get("manifest")
    if manifest:
        validation_config = copy.deepcopy(dict(config))
        validation_config["data"]["training_manifest"] = str(manifest)
        validation_config["data"].pop("limit", None)
        if section.get("part_a_manifest"):
            # The validation split has its own Part-A reference index.
            validation_config["data"]["part_a_manifest"] = str(section["part_a_manifest"])
        report, _ = validate_training_manifest(validation_config, check_audio=True)
        if report.error_count:
            raise ValueError(
                f"validation.manifest has {report.error_count} invalid row(s): {manifest}"
            )
        validation_pairs = list(iter_training_pairs(validation_config, limit=None))
        max_pairs = section.get("max_pairs")
        if max_pairs:
            validation_pairs = validation_pairs[: int(max_pairs)]
        held = {pair.pair_id for pair in validation_pairs}
        train_pairs = [pair for pair in pairs if pair.pair_id not in held]
    else:
        count = int(section.get("holdout_pairs", 0))
        if limited:
            # Smoke runs on a handful of pairs keep most of them for training.
            count = min(count, len(pairs) // 5)
        count = max(0, min(count, len(pairs) - 1))
        seed = int(config["experiment"].get("seed", 0))
        ranked = sorted(
            pairs,
            key=lambda pair: hashlib.sha256(
                f"{seed}\0validation\0{pair.pair_id}".encode("utf-8")
            ).digest(),
        )
        held = {pair.pair_id for pair in ranked[:count]}
        validation_pairs = [pair for pair in pairs if pair.pair_id in held]
        train_pairs = [pair for pair in pairs if pair.pair_id not in held]
    if not train_pairs:
        raise ValueError("validation split left no training pairs")
    return train_pairs, validation_pairs


def _run_validation(
    loaded: LoadedHibiki,
    validation_pairs: list[Any],
    *,
    cache_dir: Path,
    cache_metadata_by_id: Mapping[str, token_cache.TokenCacheMetadata],
    stream_config: StreamBuilderConfig,
    max_context_frames: int,
    device: torch.device,
    precision: str,
    loss_config: Mapping[str, Any],
    micro_batch_size: int,
) -> dict[str, Any]:
    """Mean teacher-forced loss on clean (never augmented) validation pairs.

    ``total_loss``/``text_loss`` use the run's own objective; ``native_*`` use
    the unweighted objective and are the values to compare across runs.
    """
    was_training = bool(getattr(loaded.lm, "training", False))
    loaded.lm.eval()
    weighting = weighting_from_config(loss_config)
    entity_tags = _entity_tags(loss_config)
    total = text = audio = native_total = native_text = 0.0
    critical_sum = 0.0
    critical_tokens = 0
    codebooks = [0.0] * 16
    count = 0
    started = time.perf_counter()
    try:
        with torch.no_grad():
            for offset in range(0, len(validation_pairs), micro_batch_size):
                chunk = validation_pairs[offset : offset + micro_batch_size]
                streams = []
                for pair in chunk:
                    entry = token_cache.load_token_cache(
                        cache_dir, cache_metadata_by_id[pair.pair_id]
                    )
                    if entry is None:
                        raise ValueError(
                            f"Validation pair {pair.pair_id!r} has no token cache; run prepare-tokens"
                        )
                    streams.append(
                        _stream_from_cache(pair, entry, loaded, stream_config, max_context_frames)
                    )
                weights, critical_mask = _text_weight_batch(
                    streams, weighting, [entity_tags.get(pair.pair_id) for pair in chunk]
                )
                result = _forward_loss(
                    loaded.lm,
                    collate_streams(streams),
                    device=device,
                    precision=precision,
                    loss_config=loss_config,
                    text_token_weights=weights,
                    text_critical_mask=critical_mask,
                )
                weight = len(chunk)
                total += float(result.total.detach().float().cpu()) * weight
                text += float(result.text_loss.detach().float().cpu()) * weight
                audio += float(result.audio_loss.detach().float().cpu()) * weight
                native_total += float(result.native_total.detach().float().cpu()) * weight
                native_text += float(result.native_text_loss.detach().float().cpu()) * weight
                if result.critical_text_loss is not None:
                    critical_sum += (
                        float(result.critical_text_loss.detach().float().cpu())
                        * result.critical_count
                    )
                    critical_tokens += result.critical_count
                for index in range(16):
                    codebooks[index] += (
                        float(result.codebook_losses[index].detach().float().cpu()) * weight
                    )
                count += weight
    finally:
        if was_training:
            loaded.lm.train()
    if count == 0:
        raise ValueError("validation ran on zero pairs")
    return {
        "total_loss": total / count,
        "text_loss": text / count,
        "audio_loss": audio / count,
        "native_total_loss": native_total / count,
        "native_text_loss": native_text / count,
        "critical_text_loss": critical_sum / critical_tokens if critical_tokens else None,
        "critical_token_count": critical_tokens,
        "codebook_losses": [value / count for value in codebooks],
        "pairs": count,
        "seconds": time.perf_counter() - started,
    }


def _epoch_batches(
    lengths: list[int],
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    epoch: int,
    bucket_size: int | None = None,
) -> list[list[int]]:
    """Build deterministic length buckets and batches for an epoch."""
    rng = random.Random(seed + epoch)
    indices = list(range(len(lengths)))
    if shuffle:
        rng.shuffle(indices)
    width = max(batch_size, bucket_size or batch_size * 20)
    batches: list[list[int]] = []
    for offset in range(0, len(indices), width):
        bucket = indices[offset : offset + width]
        bucket.sort(key=lambda index: (lengths[index], index))
        batches.extend(
            bucket[start : start + batch_size]
            for start in range(0, len(bucket), batch_size)
        )
    if shuffle:
        rng.shuffle(batches)
    return batches


def train(
    config: Mapping[str, Any],
    *,
    dry_run: bool = False,
    push_to_hub: bool = False,
    hub_token: str | None = None,
    limit: int | None = None,
    max_steps: int | None = None,
    resume: str | None = None,
    loaded: LoadedHibiki | None = None,
) -> dict[str, Any]:
    """Train LM adapters from local pairs, or run one forward/backward dry run.

    The injectable ``loaded`` argument is intended for isolated CPU tests. Real
    runs load only configured local assets and never perform baseline evaluation.
    """
    if push_to_hub and dry_run:
        raise ValueError("--push-to-hub cannot be used with --dry-run")
    seed = int(config["experiment"].get("seed", 0))
    seed_everything(seed)
    device = resolve_device(str(config["model"].get("device", "auto")))
    requested_steps = int(
        config["training"]["max_steps"] if max_steps is None else max_steps
    )
    if requested_steps <= 0:
        raise ValueError("max_steps must be positive")
    effective_limit = limit if limit is not None else config["data"].get("limit")
    if effective_limit is not None and int(effective_limit) <= 0:
        raise ValueError("limit must be positive")
    if push_to_hub and effective_limit is not None:
        raise ValueError(
            "--push-to-hub requires the complete training manifest; remove --limit "
            "and clear data.limit"
        )

    precision = str(config["training"].get("precision", "float32")).lower()
    if precision in ("float16", "fp16"):
        raise ValueError(
            "float16 precision is not supported by this pilot; use bf16 or float32"
        )
    if precision not in ("bf16", "bfloat16", "float32", "fp32"):
        raise ValueError(
            f"Unsupported training precision {precision!r}; use bf16 or float32"
        )

    # Validate before model loading so missing manifests/audio fail with a useful
    # local-data message rather than an unrelated model-loading error.
    report, _ = validate_training_manifest(config, check_audio=True)
    if report.error_count:
        details = [
            f"line {entry.line_number} ({entry.pair_id or 'unparsed'}): "
            + "; ".join(entry.errors)
            for entry in report.entries
            if entry.errors
        ]
        raise ValueError("Training manifest has invalid rows:\n" + "\n".join(details[:20]))
    pairs = list(iter_training_pairs(config, limit=effective_limit))
    if not pairs:
        raise ValueError("Training-pair manifest contains no usable pairs")
    pairs, validation_pairs = _split_validation(
        config, pairs, limited=effective_limit is not None
    )
    skipped_ids = _read_skipped(Path(config["data"]["cache_dir"]).expanduser())
    skipped_train = [p.pair_id for p in pairs if p.pair_id in skipped_ids]
    skipped_validation = [p.pair_id for p in validation_pairs if p.pair_id in skipped_ids]
    pairs = [p for p in pairs if p.pair_id not in skipped_ids]
    validation_pairs = [p for p in validation_pairs if p.pair_id not in skipped_ids]
    if not pairs:
        raise ValueError("Every training pair was skipped during prepare-tokens")
    # v8: label-driven oversampling (data.oversample). Copy k of a pair gets its own
    # augmentation key; with oversampling off every pair has copy 0 (unchanged behaviour).
    oversample_section = config["data"].get("oversample") or {}
    oversample_summary: dict[str, Any] | None = None
    if oversample_section.get("enabled"):
        oversample.validate_oversample(oversample_section)
        split_rows = oversample.load_split_rows(oversample_section["split_manifest"])
        # Look up the HINDI record id: an en_alt pair (id "<rid>__alt00") gets its clip's factor.
        factors = oversample.repeat_factors(
            [p.part_a_record_id for p in pairs], oversample_section["rules"], split_rows
        )
        oversample_summary = oversample.summary([p.part_a_record_id for p in pairs], factors, split_rows)
        pairs, pair_copies = oversample.expand(pairs, factors)
    else:
        pair_copies = [0] * len(pairs)
    # v9: en_text + en_alt targets of one Hindi clip form a group; one variant per group per epoch.
    group_section = config["data"].get("group_targets") or {}
    target_groups_list = (
        target_groups.build_groups([p.part_a_record_id for p in pairs], pair_copies)
        if group_section.get("enabled") else None
    )
    validation = _validation_section(config)
    augmentation = augmentation_settings(config)
    weighting = weighting_from_config(config.get("loss", {}))
    entity_tags = _entity_tags(config.get("loss", {}))

    loaded = loaded or _load_model(config, device)
    loaded.mimi.eval()
    for parameter in loaded.mimi.parameters():
        parameter.requires_grad_(False)
    loaded.lm.train()
    stream_config = _stream_config(config, loaded.lm)
    max_context_frames = _max_context_frames(config, loaded)
    training = config["training"]
    accumulation = int(training["gradient_accumulation_steps"])
    micro_batch_size = int(training["micro_batch_size"])
    if accumulation <= 0 or micro_batch_size <= 0:
        raise ValueError("gradient_accumulation_steps and micro_batch_size must be positive")
    optimizer, scheduler = _make_optimizer_and_scheduler(loaded, config, requested_steps)

    part_a_hash = sha256_file(config["data"]["part_a_manifest"])
    asset_fingerprints = _asset_revision_fingerprints(config)
    cache_dir = Path(config["data"]["cache_dir"]).expanduser()
    cache_metadata_by_id = {
        pair.pair_id: _cache_metadata(
            pair,
            config,
            part_a_hash,
            stream_config,
            asset_fingerprints,
        )
        for pair in [*pairs, *validation_pairs]
    }
    missing_validation = [
        pair.pair_id
        for pair in validation_pairs
        if token_cache.load_token_cache(cache_dir, cache_metadata_by_id[pair.pair_id]) is None
    ]
    if missing_validation:
        raise ValueError(
            f"Token cache is missing {len(missing_validation)} validation pair(s) "
            f"{missing_validation[:10]}; run prepare-tokens with the same config first"
        )
    cached_source_shapes: dict[str, tuple[int, ...]] = {}
    cached_lengths: list[int] = []
    cache_hits = cache_misses = 0
    missing_pairs: list[str] = []
    for pair in pairs:
        entry = token_cache.load_token_cache(
            cache_dir, cache_metadata_by_id[pair.pair_id]
        )
        if (
            entry is None
            or entry.text_tokens is None
            or entry.text_frame_indices is None
        ):
            cache_misses += 1
            missing_pairs.append(pair.pair_id)
            cached_lengths.append(0)
            continue
        if (
            entry.source_codes.ndim != 2
            or entry.target_codes.ndim != 2
            or entry.source_codes.shape[0] != 16
            or entry.target_codes.shape[0] != 16
        ):
            cache_misses += 1
            missing_pairs.append(pair.pair_id)
            cached_lengths.append(0)
            continue
        cache_hits += 1
        cached_lengths.append(int(entry.source_codes.shape[1]))
        cached_source_shapes[pair.pair_id] = tuple(entry.source_codes.shape)
    if augmentation.enabled and not missing_pairs:
        missing_variants = [
            f"{pair.pair_id}#v{variant}"
            for pair in pairs
            for variant in range(1, augmentation.variants + 1)
            if load_variant(
                cache_dir,
                cache_metadata_by_id[pair.pair_id].cache_key,
                variant,
                augmentation,
                cached_source_shapes[pair.pair_id],
            )
            is None
        ]
        if missing_variants:
            raise ValueError(
                f"Augmented Hindi token cache is missing {len(missing_variants)} variant(s) "
                f"{missing_variants[:10]}; run prepare-tokens with the same config first"
            )
    if missing_pairs:
        raise ValueError(
            f"Token cache has {cache_misses} miss(es) and {cache_hits} hit(s); "
            f"prepare missing pair(s) {missing_pairs[:10]} with "
            f"`python -m sarvam_lora_sft.cli prepare-tokens --config "
            f"{config.get('_config_path', '<config.yaml>')}` before training. "
            "Training never encodes Mimi inside epochs or workers."
        )

    shuffle = bool(config["data"].get("shuffle", False))
    bucket_size = training.get("length_bucket_size")
    if bucket_size is not None:
        bucket_size = int(bucket_size)
        if bucket_size < micro_batch_size:
            raise ValueError("training.length_bucket_size must be >= micro_batch_size")
    batch_plan_sha256 = _hash_text(
        json.dumps(
            {
                "pair_ids": [pair.pair_id for pair in pairs],
                "token_cache_keys": [
                    cache_metadata_by_id[pair.pair_id].cache_key for pair in pairs
                ],
                "timeline_lengths": cached_lengths,
                "seed": seed,
                "shuffle": shuffle,
                "micro_batch_size": micro_batch_size,
                "gradient_accumulation_steps": accumulation,
                "length_bucket_size": bucket_size,
                "group_targets": bool(target_groups_list),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )

    def batches_for(epoch_index: int) -> list[list[int]]:
        """Pair-index batches for an epoch; with grouping, over one variant per Hindi clip."""
        if target_groups_list is None:
            return _epoch_batches(cached_lengths, batch_size=micro_batch_size, shuffle=shuffle,
                                  seed=seed, epoch=epoch_index, bucket_size=bucket_size)
        active = target_groups.active_indices(target_groups_list, seed, epoch_index)
        local = _epoch_batches([cached_lengths[i] for i in active], batch_size=micro_batch_size,
                               shuffle=shuffle, seed=seed, epoch=epoch_index, bucket_size=bucket_size)
        return [[active[j] for j in batch] for batch in local]

    run_metadata = _run_metadata(
        config,
        loaded,
        device,
        pairs,
        cache_metadata_by_id,
        cache_hits,
        cache_misses,
        asset_fingerprints,
        run_id=uuid4().hex,
    )
    run_metadata["validation"] = {
        "enabled": bool(validation.get("enabled", False)),
        "source": "manifest" if validation.get("manifest") else "holdout",
        "pair_ids": [pair.pair_id for pair in validation_pairs],
        "every_steps": int(validation.get("every_steps", 0) or 0),
    }
    run_metadata["augmentation"] = {
        "enabled": augmentation.enabled,
        "variants": augmentation.variants,
        "seed": augmentation.seed,
        "augment_config_sha256": augmentation.config_sha256,
        "applies_to": "hindi_source_only",
        "selection": "sha256(seed, epoch, pair_id) % (variants + 1); 0 = clean",
    }
    run_metadata["loss_objective"] = {
        "name": "native+critical_token_weighting" if weighting.enabled else "native",
        "critical_token_weighting": dataclasses.asdict(weighting),
        "formula": (
            "L_text = sum(m*w*CE)/sum(m*w), w = min(w_max, 1 + beta_N*n + beta_C*c + beta_E*e)"
            if weighting.enabled
            else "native multistream CE"
        ),
        "tagging": "lexicon match on reference English words (critical_tokens.py)"
        + (f"; entities from {(config.get('loss', {}).get('critical_token_weighting') or {}).get('entity_tags_file')}"
           f" ({len(entity_tags)} pairs tagged)" if entity_tags else "; no entity tags"),
    }
    run_metadata["group_targets"] = (
        {"enabled": True, **target_groups.summary(target_groups_list),
         "selection": "sha256(seed, 'group', epoch, part_a_record_id, copy) % n_variants"}
        if target_groups_list else {"enabled": False}
    )
    run_metadata["oversample"] = {
        "enabled": oversample_summary is not None,
        "rules": list(oversample_section.get("rules") or []),
        "split_manifest": oversample_section.get("split_manifest"),
        "summary": oversample_summary,
        "rule_combination": "max factor over matching rules",
    }
    run_metadata["skipped_pairs"] = {
        "train": skipped_train,
        "validation": skipped_validation,
        "source": SKIPPED_PAIRS_FILE,
    }
    run_metadata["lr_schedule"] = {
        "schedule": str(training.get("lr_schedule", "constant")),
        "warmup_steps": int(training.get("warmup_steps", 0)),
        "min_lr_ratio": float(training.get("min_lr_ratio", 0.0)),
    }
    _write_run_metadata(_output_dir(config) / "run_metadata.json", run_metadata)
    run_id = str(run_metadata["run_id"])
    log_path = _output_dir(config) / "logs" / "train.jsonl"
    validation_log_path = _output_dir(config) / "logs" / "validation.jsonl"

    state: dict[str, Any] = {
        "run_id": run_id,
        "global_step": 0,
        "epoch": 0,
        "batch_cursor": 0,
        "batch_cursor_unit": "length_bucket_batches",
        "batch_plan_sha256": batch_plan_sha256,
    }
    resume_path = resume or config.get("checkpoint", {}).get("resume")
    if resume_path:
        resumed_state = _read_resume(
            resume_path,
            loaded,
            optimizer,
            scheduler,
            device,
            run_metadata,
        )
        if resumed_state.get("batch_cursor_unit") != "length_bucket_batches":
            raise ValueError(
                "Resume checkpoint has no compatible length-bucket batch cursor; "
                "cannot safely restore sampler position"
            )
        if resumed_state.get("batch_plan_sha256") != batch_plan_sha256:
            raise ValueError(
                "Resume dataset/order/batch settings differ from the checkpoint; "
                "cannot safely restore sampler position"
            )
        saved_run_id = resumed_state.get("run_id")
        if isinstance(saved_run_id, str) and saved_run_id.strip():
            run_id = saved_run_id
            run_metadata["run_id"] = run_id
            _write_run_metadata(_output_dir(config) / "run_metadata.json", run_metadata)
        state = {
            "run_id": run_id,
            "global_step": int(resumed_state.get("global_step", 0)),
            "epoch": int(resumed_state.get("epoch", 0)),
            "batch_cursor": int(resumed_state.get("batch_cursor", 0)),
            "batch_cursor_unit": "length_bucket_batches",
            "batch_plan_sha256": batch_plan_sha256,
        }
    init_adapter = config.get("checkpoint", {}).get("init_adapter")
    if init_adapter and not resume_path:
        # v8 warm start: adapter weights only (strict), fresh optimizer/schedule, step 0.
        run_metadata["init_adapter"] = _load_init_adapter(init_adapter, loaded, device)
        _write_run_metadata(_output_dir(config) / "run_metadata.json", run_metadata)
    starting_global_step = int(state["global_step"])
    pair_usage_counts: Counter[str] = Counter()
    if (
        state["global_step"] >= requested_steps
        and not dry_run
        and not push_to_hub
    ):
        return {
            **state,
            "dry_run": False,
            "message": "Checkpoint is already at or beyond max_steps",
            "memory": gpu_memory_bytes(device),
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "run_metadata_path": str(_output_dir(config) / "run_metadata.json"),
        }

    interval = int(
        training.get(
            "checkpoint_every_steps",
            training.get("save_every", training.get("log_every", 1)),
        )
    )
    interval = max(1, interval)
    metrics: dict[str, Any] = {}
    tracker = Tracker(
        config,
        run_id=run_id,
        output_dir=_output_dir(config),
        enabled=None if not dry_run else False,
    )
    validation_every = int(validation.get("every_steps", 0) or 0)
    last_validation: dict[str, Any] | None = None
    best_validation: dict[str, Any] | None = None
    if resume_path and not dry_run:
        # Carry the pre-resume best forward; otherwise the first validation after a resume
        # would overwrite best_validation.json even when it is worse.
        best_validation = _load_best_validation(_output_dir(config), run_id, int(state["global_step"]))
    curves_path: Path | None = None

    def validate_now() -> None:
        nonlocal last_validation, best_validation, curves_path
        if dry_run or not validation_pairs:
            return
        result = _run_validation(
            loaded,
            validation_pairs,
            cache_dir=cache_dir,
            cache_metadata_by_id=cache_metadata_by_id,
            stream_config=stream_config,
            max_context_frames=max_context_frames,
            device=device,
            precision=precision,
            loss_config=config.get("loss", {}),
            micro_batch_size=micro_batch_size,
        )
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "global_step": int(state["global_step"]),
            "dry_run": False,
            **result,
        }
        _append_jsonl(validation_log_path, record)
        tracker.log(validation_metrics(record), step=int(state["global_step"]))
        last_validation = record
        if best_validation is None or record["total_loss"] < best_validation["total_loss"]:
            best_validation = record
            best_pointer = _output_dir(config) / "checkpoints" / "best_validation.json"
            best_pointer.parent.mkdir(parents=True, exist_ok=True)
            best_pointer.write_text(
                json.dumps(
                    {
                        "run_id": run_id,
                        "global_step": record["global_step"],
                        "checkpoint": f"step_{int(record['global_step']):08d}",
                        "total_loss": record["total_loss"],
                        "text_loss": record["text_loss"],
                        "audio_loss": record["audio_loss"],
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        curves_path = plot_loss_curves(_output_dir(config), run_id)

    if validation.get("at_start", True):
        # Step-0 (or resume-point) validation is the unchanged-model baseline.
        validate_now()
    while state["global_step"] < requested_steps or dry_run:
        epoch = int(state["epoch"])
        cursor = int(state["batch_cursor"])
        batches = batches_for(epoch)
        if cursor >= len(batches):
            state["epoch"] = epoch + 1
            state["batch_cursor"] = 0
            if dry_run:
                cursor = 0
                epoch = int(state["epoch"])
                batches = batches_for(epoch)
            else:
                continue
        batch_group = batches[cursor : cursor + accumulation]
        if not batch_group:
            state["epoch"] = epoch + 1
            state["batch_cursor"] = 0
            continue

        step_started = time.perf_counter()
        data_started = step_started
        micro_batches: list[Any] = []
        group_audio_seconds = 0.0
        sample_count = 0
        step_variants: list[int] = []
        for batch_indices in batch_group:
            examples = []
            for pair_index in batch_indices:
                pair = pairs[pair_index]
                entry = token_cache.load_token_cache(
                    cache_dir, cache_metadata_by_id[pair.pair_id]
                )
                if entry is None:
                    raise ValueError(
                        f"Token cache entry for pair {pair.pair_id!r} became unreadable; "
                    "rerun `python -m sarvam_lora_sft.cli prepare-tokens --config ...`."
                    )
                variant = choose_variant(
                    augmentation, epoch, oversample.variant_key(pair.pair_id, pair_copies[pair_index])
                )
                if variant:
                    augmented_codes = load_variant(
                        cache_dir,
                        cache_metadata_by_id[pair.pair_id].cache_key,
                        variant,
                        augmentation,
                        tuple(entry.source_codes.shape),
                    )
                    if augmented_codes is None:
                        raise ValueError(
                            f"Augmented variant {variant} for pair {pair.pair_id!r} became "
                            "unreadable; rerun prepare-tokens"
                        )
                    entry = dataclasses.replace(entry, source_codes=augmented_codes)
                step_variants.append(variant)
                stream = _stream_from_cache(
                    pair,
                    entry,
                    loaded,
                    stream_config,
                    max_context_frames,
                )
                examples.append(stream)
                group_audio_seconds += float(entry.durations.sum().item())
                sample_count += 1
            micro_batches.append(
                (collate_streams(examples), *_text_weight_batch(
                    examples, weighting, [entity_tags.get(pairs[i].pair_id) for i in batch_indices]
                ))
            )
        data_seconds = time.perf_counter() - data_started

        optimizer.zero_grad(set_to_none=True)
        loss_results = []
        with StageTimer(device) as model_timer:
            for batch, text_weights, critical_mask in micro_batches:
                result = _forward_loss(
                    loaded.lm,
                    batch,
                    device=device,
                    precision=precision,
                    loss_config=config.get("loss", {}),
                    backward_divisor=float(len(micro_batches)),
                    text_token_weights=text_weights,
                    text_critical_mask=critical_mask,
                )
                loss_results.append(result)

        optimizer_seconds = 0.0
        grad_norm: float | None = None
        if not dry_run:
            optimizer_started = time.perf_counter()
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    [p for p in loaded.lm.parameters() if p.requires_grad],
                    float(training["max_grad_norm"]),
                )
            )
            optimizer.step()
            scheduler.step()
            optimizer_seconds = time.perf_counter() - optimizer_started
            state["global_step"] += 1
            next_cursor = cursor + len(batch_group)
            if next_cursor >= len(batches):
                state["epoch"] = epoch + 1
                state["batch_cursor"] = 0
            else:
                state["epoch"] = epoch
                state["batch_cursor"] = next_cursor

        step_seconds = time.perf_counter() - step_started
        step_pair_ids = [
            pairs[pair_index].pair_id
            for batch_indices in batch_group
            for pair_index in batch_indices
        ]
        if not dry_run:
            pair_usage_counts.update(step_pair_ids)
        text_loss = sum(
            float(result.text_loss.detach().float().cpu()) for result in loss_results
        ) / len(loss_results)
        audio_loss = sum(
            float(result.audio_loss.detach().float().cpu()) for result in loss_results
        ) / len(loss_results)
        codebook_losses = [
            sum(
                float(result.codebook_losses[index].detach().float().cpu())
                for result in loss_results
            )
            / len(loss_results)
            for index in range(16)
        ]
        codebook_counts = [
            sum(result.codebook_counts[index] for result in loss_results)
            for index in range(16)
        ]
        total_loss = sum(
            float(result.total.detach().float().cpu()) for result in loss_results
        ) / len(loss_results)
        memory = gpu_memory_bytes(device)
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "global_step": state["global_step"],
            "epoch": epoch,
            "dry_run": dry_run,
            "pair_ids": step_pair_ids,
            "total_loss": total_loss,
            "text_loss": text_loss,
            "audio_loss": audio_loss,
            "native_total_loss": _mean_optional([r.native_total for r in loss_results]),
            "native_text_loss": _mean_optional([r.native_text_loss for r in loss_results]),
            "critical_text_loss": _mean_optional([r.critical_text_loss for r in loss_results]),
            "critical_token_count": sum(r.critical_count for r in loss_results),
            "content_kl": _mean_optional([r.content_kl for r in loss_results]),
            "codebook_losses": codebook_losses,
            "text_count": sum(result.text_count for result in loss_results),
            "codebook_counts": codebook_counts,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "grad_norm": grad_norm,
            "augmentation_variants": step_variants,
            "augmented_fraction": (
                sum(1 for variant in step_variants if variant) / len(step_variants)
                if step_variants
                else 0.0
            ),
            "timings_seconds": {
                "cache_and_stream_build": data_seconds,
                "forward_backward": model_timer.elapsed_seconds,
                "optimizer": optimizer_seconds,
                "step_total": step_seconds,
            },
            "memory_bytes": memory,
            "throughput": {
                "samples": sample_count,
                "audio_seconds": group_audio_seconds,
                "samples_per_second": sample_count / max(step_seconds, 1e-12),
                "audio_seconds_per_second": group_audio_seconds
                / max(step_seconds, 1e-12),
            },
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
        }
        _append_jsonl(log_path, record)
        if not dry_run:
            tracker.log(step_metrics(record), step=int(state["global_step"]))
        metrics = {
            "loss": total_loss,
            "text_loss": text_loss,
            "audio_loss": audio_loss,
            "codebook_losses": codebook_losses,
            "codebook_counts": codebook_counts,
            "forward_backward_seconds": model_timer.elapsed_seconds,
            "memory": memory,
            "optimizer_step_performed": not dry_run,
        }

        if dry_run:
            optimizer.zero_grad(set_to_none=True)
            break
        if validation_every and (
            state["global_step"] % validation_every == 0
            or state["global_step"] >= requested_steps
        ):
            validate_now()
        if state["global_step"] % interval == 0:
            _save(config, loaded, optimizer, scheduler, state, device, run_metadata)
            _prune_checkpoints(
                config,
                protect_steps=(
                    {int(best_validation["global_step"])} if best_validation else set()
                ),
            )
        if state["global_step"] >= requested_steps:
            break

    if not dry_run and state["global_step"] > 0:
        checkpoint_dir = _output_dir(config) / "checkpoints" / f"step_{state['global_step']:08d}"
        if not checkpoint_dir.exists():
            _save(config, loaded, optimizer, scheduler, state, device, run_metadata)
    training_summary_path = None
    if not dry_run and state["global_step"] >= requested_steps:
        training_summary_path = _output_dir(config) / "training_summary.json"
        run_pair_usage_counts = _pair_usage_from_log(log_path, run_id)
        used_ids = sorted(run_pair_usage_counts)
        manifest_ids = {pair.pair_id for pair in pairs}
        training_summary = {
            "status": "completed",
            "run_id": run_id,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "training_manifest_sha256": sha256_file(
                config["data"]["training_manifest"]
            ),
            "part_a_manifest_sha256": sha256_file(config["data"]["part_a_manifest"]),
            "manifest_pair_count": len(pairs),
            "global_step_start": starting_global_step,
            "global_step_end": int(state["global_step"]),
            "configured_max_steps": requested_steps,
            "optimizer_steps_this_invocation": (
                int(state["global_step"]) - starting_global_step
            ),
            "micro_batch_size": micro_batch_size,
            "gradient_accumulation_steps": accumulation,
            "pair_presentations_this_invocation": sum(pair_usage_counts.values()),
            "unique_pairs_used_this_invocation": len(pair_usage_counts),
            "all_manifest_pairs_used_this_invocation": (
                set(pair_usage_counts) == manifest_ids
            ),
            "pair_presentations_for_run": sum(run_pair_usage_counts.values()),
            "unique_pairs_used_for_run": len(run_pair_usage_counts),
            "all_manifest_pairs_used_for_run": set(used_ids) == manifest_ids,
            "pair_ids_used_for_run": used_ids,
            "pair_presentation_counts_for_run": dict(
                sorted(run_pair_usage_counts.items())
            ),
            "training_log": "training_run.jsonl",
            "coverage_scope": "all logged optimizer steps sharing this run_id",
            "validation_pair_count": len(validation_pairs),
            "validation_pair_ids": [pair.pair_id for pair in validation_pairs],
            "last_validation": last_validation,
            "best_validation": best_validation,
            "augmentation": run_metadata["augmentation"],
        }
        _write_run_metadata(training_summary_path, training_summary)
        _write_training_run_log(
            log_path,
            _output_dir(config) / "training_run.jsonl",
            run_id,
        )
    if not dry_run and state["global_step"] > starting_global_step:
        curves_path = plot_loss_curves(_output_dir(config), run_id) or curves_path
        if curves_path is not None:
            tracker.log_image("curves/loss_curves", curves_path, step=int(state["global_step"]))
        if last_validation is not None:
            tracker.summary(
                {
                    "final_val_total_loss": last_validation["total_loss"],
                    "final_val_text_loss": last_validation["text_loss"],
                    "final_val_audio_loss": last_validation["audio_loss"],
                }
            )
    wandb_url = tracker.url
    tracker.finish()
    hub_upload = None
    if push_to_hub:
        if dry_run or state["global_step"] < requested_steps:
            raise RuntimeError("Refusing Hub upload before training has completed")
        if training_summary_path is None:
            raise RuntimeError(
                "Refusing Hub upload because no completed training summary was written"
            )
        final_summary = json.loads(
            training_summary_path.read_text(encoding="utf-8")
        )
        if final_summary.get("all_manifest_pairs_used_for_run") is not True:
            raise RuntimeError(
                "Refusing Hub upload because this run did not use every pair in the "
                "complete training manifest at least once"
            )
        checkpoint_dir, selection = _hub_checkpoint(config, int(state["global_step"]))
        from .hub_upload import upload_adapter_checkpoint

        hub_config = config.get("hub", {})
        hub_upload = upload_adapter_checkpoint(
            checkpoint_dir,
            repo_id=hub_config.get("repo_id", "saurabhiitbhu/basecheckpoint"),
            adapter_directory=hub_config.get(
                "adapter_directory", "lora_adapters/sarvam_global_lora_r32"
            ),
            training_artifacts=_training_artifact_paths(config),
            selection=selection,
            **({"token": hub_token} if hub_token else {}),
        )
    return {
        **state,
        **metrics,
        "dry_run": dry_run,
        "memory": gpu_memory_bytes(device),
        "runtime": runtime_metadata(device),
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "run_metadata_path": str(_output_dir(config) / "run_metadata.json"),
        "training_log_path": str(log_path),
        "validation_pairs": len(validation_pairs),
        "last_validation": last_validation,
        "best_validation": best_validation,
        "loss_curves_png": str(curves_path) if curves_path is not None else None,
        "wandb_url": wandb_url,
        **(
            {"training_summary_path": str(training_summary_path)}
            if training_summary_path is not None
            else {}
        ),
        **({"hub_upload": hub_upload} if hub_upload is not None else {}),
    }


def _load_best_validation(output_dir: Path, run_id: str, resume_step: int) -> dict[str, Any] | None:
    """Best validation record of this run up to the resume step, or None.

    Read from logs/validation.jsonl (all records of this run_id at or before the resume
    step; lines written after the checkpoint by a crashed segment are ignored), falling
    back to checkpoints/best_validation.json."""
    best: dict[str, Any] | None = None
    log = output_dir / "logs" / "validation.jsonl"
    if log.is_file():
        for line in log.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                record.get("run_id") == run_id
                and not record.get("dry_run")
                and int(record.get("global_step", -1)) <= resume_step
                and isinstance(record.get("total_loss"), (int, float))
                and (best is None or record["total_loss"] < best["total_loss"])
            ):
                best = record
    if best is None:
        pointer = output_dir / "checkpoints" / "best_validation.json"
        if pointer.is_file():
            saved = json.loads(pointer.read_text(encoding="utf-8"))
            if saved.get("run_id") == run_id and int(saved.get("global_step", -1)) <= resume_step:
                best = saved
    return best


def _hub_checkpoint(config: Mapping[str, Any], final_step: int) -> tuple[Path, dict[str, Any]]:
    """The checkpoint to push: the best-validation one (the same one the
    after-training evaluation scores), else the final step when no validation
    ran. If validation never beat the step-0 (base) score there is no
    fine-tuned 'best'; the final step is pushed and that is recorded."""
    root = _output_dir(config) / "checkpoints"
    final_dir = root / f"step_{final_step:08d}"
    pointer = root / "best_validation.json"
    if pointer.is_file():
        best = json.loads(pointer.read_text(encoding="utf-8"))
        step = int(best["global_step"])
        if step > 0:
            best_dir = root / best["checkpoint"]
            if not best_dir.is_dir():
                raise RuntimeError(
                    f"Refusing Hub upload because the best checkpoint is missing: {best_dir}"
                )
            return best_dir, {"selected_by": "best_validation", **best, "final_step": final_step}
        selection = {"selected_by": "final_step", "reason": "validation never improved on step 0 (base)",
                     "best_validation": best, "final_step": final_step}
    else:
        selection = {"selected_by": "final_step", "reason": "no validation", "final_step": final_step}
    if not final_dir.is_dir():
        raise RuntimeError(
            f"Refusing Hub upload because the final checkpoint is missing: {final_dir}"
        )
    return final_dir, selection


def _training_artifact_paths(
    config: Mapping[str, Any]
) -> dict[str, Path]:
    """Resolve the explicit, non-audio artifact allowlist for Hub export."""
    manifest = Path(config["data"]["training_manifest"]).expanduser()
    output_dir = _output_dir(config)
    paths = {
        "training_pairs.jsonl": manifest,
        "training_pairs.part_a_reference.jsonl": Path(
            config["data"]["part_a_manifest"]
        ).expanduser(),
        "training_pairs.summary.json": manifest.with_name(
            f"{manifest.stem}.summary.json"
        ),
        "training_run.jsonl": output_dir / "training_run.jsonl",
        "train.jsonl": output_dir / "logs" / "train.jsonl",
        "run_metadata.json": output_dir / "run_metadata.json",
        "training_summary.json": output_dir / "training_summary.json",
    }
    validation_manifest = (config.get("validation") or {}).get("manifest")
    optional = {"validation.jsonl": output_dir / "logs" / "validation.jsonl"}
    if validation_manifest:
        val = Path(validation_manifest).expanduser()
        optional["validation_pairs.jsonl"] = val
        optional["validation_pairs.summary.json"] = val.with_name(f"{val.stem}.summary.json")
    paths.update({name: path for name, path in optional.items() if path.is_file()})
    return paths


def _write_training_run_log(source: Path, destination: Path, run_id: str) -> None:
    """Write final step records for this run, excluding smoke/replayed entries."""
    lines = _final_run_log_lines(source, run_id)
    if not lines:
        raise ValueError(f"No completed training log entries found for run {run_id}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _pair_usage_from_log(path: Path, run_id: str) -> Counter[str]:
    """Aggregate actual non-dry-run pair IDs, including resumed run segments."""
    usage: Counter[str] = Counter()
    for line in _final_run_log_lines(path, run_id):
        record = json.loads(line)
        pair_ids = record.get("pair_ids", [])
        if isinstance(pair_ids, list):
            usage.update(pair_id for pair_id in pair_ids if isinstance(pair_id, str))
    return usage


def _final_run_log_lines(path: Path, run_id: str) -> list[str]:
    """Select the latest non-dry-run log line per global step for one run ID."""
    if not path.is_file():
        return []
    latest_by_step: dict[int, str] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid training log JSON at {path}:{line_number}"
                ) from exc
            if (
                not isinstance(record, Mapping)
                or record.get("run_id") != run_id
                or record.get("dry_run") is not False
            ):
                continue
            step = record.get("global_step")
            if isinstance(step, int) and not isinstance(step, bool) and step > 0:
                # On resume, later retries replace pre-crash log lines for the
                # same step; the optimizer checkpoint is the source of truth.
                latest_by_step[step] = line.rstrip("\r\n")
    return [latest_by_step[step] for step in sorted(latest_by_step)]


def _write_run_metadata(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def _hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _word_times_digest(pair: Any) -> str:
    payload = [[float(word.start), float(word.end), word.text] for word in pair.target_words]
    plan = getattr(pair, "target_plan", None)
    if plan:
        # The padded target audio depends on the plan, so the cache must too.
        digest = {"head_frames": plan["head_frames"], "insertions": [list(i) for i in plan["insertions"]]}
        for key in ("tail_frames", "fade_ms", "source_end_s"):   # v9 keys: only when present, so old caches keep their keys
            if plan.get(key):
                digest[key] = plan[key]
        payload.append(digest)
    return _hash_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def _cache_timeline(
    *,
    target_frames: int,
    source_frames: int,
    source_duration: float,
    stream_config: StreamBuilderConfig,
) -> tuple[int, int, int]:
    clock = stream_config.clock
    target_eos_frame = target_frames
    source_eos_boundary = clock.frames_for_duration_ceil(source_duration)
    total_frames = max(
        target_frames + int(stream_config.max_target_audio_delay or 0),
        source_frames,
        source_eos_boundary + 1,
        target_eos_frame + 1,
    )
    return total_frames, source_eos_boundary, target_eos_frame


def _alignment_fingerprint(stream_config: StreamBuilderConfig) -> dict[str, Any]:
    alignment = stream_config.text_alignment
    return {
        "frame_rate": float(alignment.frame_rate),
        "rounding": TimestampRounding(alignment.rounding).value,
        "pad_token_id": int(alignment.pad_token_id),
        "epad_token_id": int(alignment.epad_token_id),
        "shift_first_word_at_zero": bool(alignment.shift_first_word_at_zero),
        "collision_policy": str(alignment.collision_policy),
    }


def _cache_metadata(
    pair: Any,
    config: Mapping[str, Any],
    part_a_manifest_sha256: str,
    stream_config: StreamBuilderConfig,
    asset_fingerprints: Mapping[str, str] | None = None,
) -> token_cache.TokenCacheMetadata:
    assets = config["assets"]
    support_revision = assets.get("expected_support_assets_revision")
    base_revision = assets.get("base_checkpoint_revision")
    mimi_revision = assets.get("mimi_checkpoint_revision") or support_revision
    tokenizer_revision = assets.get("tokenizer_revision") or support_revision
    if not all((base_revision, mimi_revision, tokenizer_revision)):
        raise ValueError(
            "Token cache identity requires assets.base_checkpoint_revision and "
            "Mimi/tokenizer revisions (or assets.expected_support_assets_revision)"
        )
    if asset_fingerprints is None:
        asset_fingerprints = _asset_revision_fingerprints(config)
    return token_cache.TokenCacheMetadata(
        pair_id=pair.pair_id,
        part_a_id=pair.part_a_record_id,
        source_audio_sha256=sha256_file(pair.source_audio),
        target_audio_sha256=sha256_file(pair.target_audio),
        part_a_manifest_sha256=part_a_manifest_sha256,
        target_text_sha256=_hash_text(pair.target_text),
        target_word_timing_sha256=_word_times_digest(pair),
        base_checkpoint_revision=(
            f"{assets.get('base_checkpoint_repo', 'unqualified-repo')}@"
            f"{base_revision}@sha256:{asset_fingerprints['base_checkpoint']}"
        ),
        mimi_checkpoint_revision=(
            f"{mimi_revision}@sha256:{asset_fingerprints['mimi_checkpoint']}"
        ),
        tokenizer_revision=(
            f"{tokenizer_revision}@sha256:{asset_fingerprints['tokenizer']}"
        ),
        preprocessing_config={
            "sample_rate": int(config["data"]["sample_rate"]),
            "frame_rate": float(config["data"]["frame_rate"]),
            "frame_samples": int(config["data"]["frame_samples"]),
            "part_a_revision": str(config["data"]["part_a_revision"]),
            "upstream_config_sha256": asset_fingerprints["upstream_config"],
            "upstream_config_sha256": asset_fingerprints["upstream_config"],
            "text_eos_policy": stream_config.text_eos_policy,
            "text_eos_frame_rule": "immediately_after_target_mimi_frames",
            "source_eos_boundary_rule": "ceil(source_duration*frame_rate)",
            "source_extension": "zero_pad_temporary_waveform_to_combined_timeline",
            "max_target_audio_delay": int(
                stream_config.max_target_audio_delay or 0
            ),
            "timeline_formula": (
                "max(target_frames+max_target_audio_delay,source_frames,"
                "source_eos_boundary+1,target_eos_frame+1)"
            ),
            "alignment": _alignment_fingerprint(stream_config),
        },
        codebook_count=16,
        frame_rate=float(config["data"]["frame_rate"]),
        code_version=CODE_VERSION,
    )


def _asset_revision_fingerprints(config: Mapping[str, Any]) -> dict[str, str]:
    """Bind cache identity to the bytes at the configured local asset paths."""
    assets = config["assets"]
    path_keys = {
        "base_checkpoint": "base_checkpoint",
        "upstream_config": "upstream_config",
        "mimi_checkpoint": "mimi_checkpoint",
        "tokenizer": "tokenizer",
    }
    fingerprints: dict[str, str] = {}
    expected_hashes = assets.get("expected_sha256", {})
    for name, config_key in path_keys.items():
        value = assets.get(config_key)
        if not value:
            raise ValueError(f"assets.{config_key} is required for cache fingerprinting")
        path = Path(value).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Local asset for cache fingerprinting is missing: {path}")
        fingerprints[name] = _cached_path_sha256(path)
        expected = expected_hashes.get(name) if isinstance(expected_hashes, Mapping) else None
        if expected is not None and fingerprints[name].lower() != str(expected).lower():
            raise ValueError(
                f"SHA-256 mismatch for assets.{config_key}: expected {expected}, "
                f"found {fingerprints[name]}"
            )
    return fingerprints


@lru_cache(maxsize=16)
def _cached_file_sha256(path: str, size: int, mtime_ns: int) -> str:
    """Hash a local asset once per process; stat data invalidates the result."""
    del size, mtime_ns  # included in the cache key to detect file replacement
    return sha256_file(path)


def _cached_path_sha256(path: str | Path) -> str:
    resolved = Path(path).expanduser().resolve()
    stat = resolved.stat()
    return _cached_file_sha256(str(resolved), stat.st_size, stat.st_mtime_ns)


def _codes_16_by_time(encoded: Any, label: str) -> Tensor:
    codes = torch.as_tensor(encoded)
    if codes.ndim == 3 and codes.shape[0] == 1:
        codes = codes[0]
    if codes.ndim != 2 or codes.shape[0] != 16:
        raise ValueError(f"Mimi {label} output must have shape [1,16,T] or [16,T]")
    if codes.dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise TypeError(f"Mimi {label} codes must be integer IDs")
    return codes.to(dtype=torch.long)


def _encode_pair_cache(
    pair: Any,
    loaded: LoadedHibiki,
    stream_config: StreamBuilderConfig,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, float, float]:
    """Encode one pair once, extending only temporary source audio with zeros."""
    clock = stream_config.clock
    source = load_source_waveform(pair, sample_rate=clock.sample_rate).to(device)
    target = load_target_waveform(pair, sample_rate=clock.sample_rate).to(device)
    source_duration = int(source.shape[-1]) / clock.sample_rate
    target_duration = int(target.shape[-1]) / clock.sample_rate
    source_frames = clock.frames_for_samples(int(source.shape[-1]))
    expected_target_frames = clock.frames_for_samples(int(target.shape[-1]))

    with torch.inference_mode():
        # The complete target waveform, including leading silence, goes directly
        # to Mimi. It is never padded, cropped, or otherwise modified.
        target_codes = _codes_16_by_time(
            encode_mimi_offline(loaded.mimi, target, name="target"), "target"
        ).cpu()
        if target_codes.shape[1] != expected_target_frames:
            raise ValueError(
                "Mimi target frame count does not match the complete target WAV timeline "
                f"for pair {pair.pair_id!r} "
                f"({target_codes.shape[1]} != {expected_target_frames})"
            )
        total_frames, source_eos_boundary, target_eos_frame = _cache_timeline(
            target_frames=int(target_codes.shape[1]),
            source_frames=source_frames,
            source_duration=source_duration,
            stream_config=stream_config,
        )
        total_samples = total_frames * clock.frame_samples
        if int(source.shape[-1]) > total_samples:
            raise ValueError(
                f"Combined timeline would crop source WAV for pair {pair.pair_id!r}"
            )
        source_for_codec = F.pad(
            source, (0, total_samples - int(source.shape[-1]))
        )
        source_codes = _codes_16_by_time(
            encode_mimi_offline(loaded.mimi, source_for_codec, name="source"),
            "source",
        ).cpu()

    if source_codes.shape[1] != total_frames:
        raise ValueError(
            f"Mimi source timeline frame mismatch for pair {pair.pair_id!r}: "
            f"{source_codes.shape[1]} != {total_frames}"
        )
    return (
        source_codes,
        target_codes,
        torch.tensor([source_frames], dtype=torch.long),
        torch.tensor([expected_target_frames], dtype=torch.long),
        torch.tensor([source_eos_boundary, target_eos_frame, total_frames], dtype=torch.long),
        source_duration,
        target_duration,
    )


def _save_pair_cache(
    pair: Any,
    config: Mapping[str, Any],
    loaded: LoadedHibiki,
    stream_config: StreamBuilderConfig,
    part_a_manifest_sha256: str,
    asset_fingerprints: Mapping[str, str],
    cache_dir: Path,
    device: torch.device,
) -> None:
    from .text_alignment import align_sentencepiece_words

    (
        source_codes,
        target_codes,
        source_lengths,
        target_lengths,
        _timeline_info,
        source_duration,
        target_duration,
    ) = _encode_pair_cache(pair, loaded, stream_config, device)
    cached_timeline_frames = int(_timeline_info[2].item())
    context_limit = _max_context_frames(config, loaded)
    if cached_timeline_frames > context_limit:
        raise ValueError(
            f"Pair {pair.pair_id!r} requires {cached_timeline_frames} timeline "
            f"frames, exceeding model.max_context_frames={context_limit}; "
            "refusing to cache a sequence that cannot be trained"
        )
    eos_id = getattr(loaded.tokenizer, "eos_id", None)
    if callable(eos_id):
        eos_id = eos_id()
    if isinstance(eos_id, bool) or not isinstance(eos_id, int) or eos_id < 0:
        raise ValueError("SentencePiece tokenizer must provide a valid eos_id()")
    alignment = align_sentencepiece_words(
        loaded.tokenizer,
        pair.target_text,
        pair.target_words,
        int(target_codes.shape[1]),
        config=stream_config.text_alignment,
        forbidden_token_ids=(eos_id,),
    )
    metadata = _cache_metadata(
        pair,
        config,
        part_a_manifest_sha256,
        stream_config,
        asset_fingerprints,
    )
    token_cache.save_token_cache(
        cache_dir,
        metadata,
        source_codes=source_codes,
        target_codes=target_codes,
        # Lengths describe original audio extents; source_codes may include the
        # explicit zero-tail through the combined target/source timeline.
        source_lengths=source_lengths,
        target_lengths=target_lengths,
        durations=[source_duration, target_duration],
        text_tokens=torch.tensor(alignment.token_ids, dtype=torch.long),
        text_frame_indices=torch.arange(
            len(alignment.token_ids), dtype=torch.long
        ),
        target_word_times=torch.tensor(
            [[word.start, word.end] for word in pair.target_words],
            dtype=torch.float64,
        ),
        # Store the actual placement after any collision reflow so cached
        # reconstruction cannot disagree with the tokens written above.
        target_word_layout=torch.tensor(
            [[word.frame_start, len(word.piece_ids)] for word in alignment.words],
            dtype=torch.long,
        ),
    )


def _alignment_from_cache(
    pair: Any,
    entry: token_cache.TokenCacheEntry,
    stream_config: StreamBuilderConfig,
) -> TextAlignment:
    if entry.text_tokens is None or entry.text_frame_indices is None:
        raise ValueError(f"Token cache entry for pair {pair.pair_id!r} has no text alignment")
    target_frames = int(entry.target_lengths.reshape(-1)[0].item())
    ids = entry.text_tokens.to(dtype=torch.long).reshape(-1)
    frame_indices = entry.text_frame_indices.to(dtype=torch.long).reshape(-1)
    expected_indices = torch.arange(target_frames, dtype=torch.long)
    if ids.numel() != target_frames or not torch.equal(frame_indices, expected_indices):
        raise ValueError(
            f"Token cache text positions for pair {pair.pair_id!r} are not a dense "
            "target-frame alignment"
        )

    lexical_words = [text for _, _, text in timed_word_ranges(pair.target_text)]
    if len(lexical_words) != len(pair.target_words):
        raise ValueError(
            f"Pair {pair.pair_id!r} target word spans do not match target text"
        )
    alignment_config = stream_config.text_alignment
    rounding = TimestampRounding(alignment_config.rounding)
    if entry.target_word_layout is None:
        raise ValueError(
            f"Token cache entry for pair {pair.pair_id!r} has no word layout; "
            "regenerate it with prepare-tokens"
        )
    layout = entry.target_word_layout.to(dtype=torch.long).reshape(-1, 2)
    if layout.shape[0] != len(pair.target_words):
        raise ValueError(
            f"Cached word layout for pair {pair.pair_id!r} has "
            f"{layout.shape[0]} rows but the pair has {len(pair.target_words)} words"
        )
    aligned_words: list[AlignedWord] = []
    piece_to_word: list[int] = []
    special_ids = {alignment_config.pad_token_id, alignment_config.epad_token_id}
    for index, (span, lexical) in enumerate(zip(pair.target_words, lexical_words)):
        frame_start = int(layout[index, 0].item())
        piece_count = int(layout[index, 1].item())
        token_end = frame_start + piece_count
        if frame_start < 0 or piece_count < 1 or token_end > target_frames:
            raise ValueError(
                f"Cached text placement for word {lexical!r} in pair "
                f"{pair.pair_id!r} is outside the target frames"
            )
        pieces = [int(value) for value in ids[frame_start:token_end].tolist()]
        if any(piece in special_ids for piece in pieces):
            raise ValueError(
                f"Cached text alignment for word {lexical!r} in pair "
                f"{pair.pair_id!r} contains a special token"
            )
        word_text = span.text if span.text is not None else lexical
        aligned_words.append(
            AlignedWord(
                text=word_text,
                start=float(span.start),
                end=float(span.end),
                frame_start=frame_start,
                piece_ids=tuple(pieces),
            )
        )
        piece_to_word.extend([index] * len(pieces))

    return TextAlignment(
        token_ids=tuple(int(value) for value in ids.tolist()),
        words=tuple(aligned_words),
        piece_to_word=tuple(piece_to_word),
        rounding=rounding,
        frame_rate=float(alignment_config.frame_rate),
    )


def _stream_from_cache(
    pair: Any,
    entry: token_cache.TokenCacheEntry,
    loaded: LoadedHibiki,
    stream_config: StreamBuilderConfig,
    max_context_frames: int,
) -> TrainingStreams:
    if entry.source_codes.ndim != 2 or entry.target_codes.ndim != 2:
        raise ValueError(f"Cached Mimi codes for pair {pair.pair_id!r} must be rank two")
    if entry.source_codes.shape[0] != 16 or entry.target_codes.shape[0] != 16:
        raise ValueError(f"Cached Mimi codes for pair {pair.pair_id!r} need 16 codebooks")
    if entry.durations.numel() < 2:
        raise ValueError(f"Cached audio durations are missing for pair {pair.pair_id!r}")
    if entry.source_lengths.numel() != 1 or entry.target_lengths.numel() != 1:
        raise ValueError(f"Cached audio lengths are malformed for pair {pair.pair_id!r}")
    source_length = int(entry.source_lengths[0].item())
    target_length = int(entry.target_lengths[0].item())
    if entry.source_codes.shape[1] < source_length:
        raise ValueError(f"Cached source tail is shorter than its source audio for {pair.pair_id!r}")
    if entry.target_codes.shape[1] != target_length:
        raise ValueError(f"Cached target code length is inconsistent for {pair.pair_id!r}")
    alignment = _alignment_from_cache(pair, entry, stream_config)

    eos_id = getattr(loaded.tokenizer, "eos_id", None)
    if callable(eos_id):
        eos_id = eos_id()
    if isinstance(eos_id, bool) or not isinstance(eos_id, int) or eos_id < 0:
        raise ValueError("SentencePiece tokenizer must provide a valid eos_id()")
    stream = build_streams(
        text_alignment=alignment,
        target_audio_codes=entry.target_codes,
        source_audio_codes=entry.source_codes,
        source_valid_duration_seconds=float(entry.durations[0].item()),
        config=stream_config,
        text_eos_token_id=eos_id,
    )
    _check_context_length(stream, max_context_frames, pair.pair_id)
    return stream


def prepare_tokens(
    config: Mapping[str, Any],
    *,
    limit: int | None = None,
    loaded: LoadedHibiki | None = None,
) -> dict[str, Any]:
    """Cache frozen Mimi codes and aligned text products for local pairs."""
    report, _ = validate_training_manifest(config, check_audio=True)
    if report.error_count:
        raise ValueError(
            f"Cannot prepare tokens: {report.error_count} invalid row(s) in "
            f"{report.manifest_path}"
        )
    pairs = list(iter_training_pairs(config, limit=limit))
    if not pairs:
        raise ValueError("Training-pair manifest contains no usable pairs")
    train_pairs, validation_pairs = _split_validation(config, pairs, limited=limit is not None)
    validation_ids = {pair.pair_id for pair in validation_pairs}
    known_ids = {pair.pair_id for pair in pairs}
    pairs = [*pairs, *(pair for pair in validation_pairs if pair.pair_id not in known_ids)]
    augmentation = augmentation_settings(config)
    device = resolve_device(str(config["model"].get("device", "auto")))
    loaded = loaded or _load_model(config, device)
    loaded.mimi.eval()
    cache_dir = Path(config["data"]["cache_dir"]).expanduser()
    part_a_hash = sha256_file(config["data"]["part_a_manifest"])
    asset_fingerprints = _asset_revision_fingerprints(config)
    stream_config = _stream_config(config, loaded.lm)
    # Optional helper worker: SARVAM_PREP_SHARD="k/n" builds only pairs with
    # index % n == k into the same cache (writes are atomic), so extra
    # processes can speed up a running preparation. Helpers never write the
    # skipped-pairs file; the main (unsharded) pass records skips.
    shard = os.environ.get("SARVAM_PREP_SHARD", "").strip()
    helper = bool(shard)
    if helper:
        k, n = (int(x) for x in shard.split("/"))
        pairs = [p for i, p in enumerate(pairs) if i % n == k]

    written = hits = misses = 0
    skipped = _read_skipped(cache_dir)
    augmented_written = augmented_reused = 0
    augmentation_counts: Counter[str] = Counter()
    for pair in pairs:
        metadata = _cache_metadata(
            pair,
            config,
            part_a_hash,
            stream_config,
            asset_fingerprints,
        )
        entry = token_cache.load_token_cache(cache_dir, metadata)
        if entry is not None and entry.text_tokens is not None:
            hits += 1
        else:
            misses += 1
            try:
                _save_pair_cache(
                    pair,
                    config,
                    loaded,
                    stream_config,
                    part_a_hash,
                    asset_fingerprints,
                    cache_dir,
                    device,
                )
            except (TextAlignmentError, StreamBuildError) as exc:
                # One unplaceable pair must not stop a 38k-pair preparation:
                # record it; training leaves it out and reports the count.
                skipped[pair.pair_id] = f"{type(exc).__name__}: {exc}"
                continue
            written += 1
            entry = None
        if augmentation.enabled and pair.pair_id not in validation_ids:
            if entry is None:
                entry = token_cache.load_token_cache(cache_dir, metadata)
            if entry is None:
                raise ValueError(f"Token cache for {pair.pair_id!r} could not be re-read")
            new, reused, applied = ensure_variants(
                pair=pair,
                clean_source_codes=entry.source_codes,
                cache_key=metadata.cache_key,
                cache_dir=cache_dir,
                settings=augmentation,
                mimi=loaded.mimi,
                encode=encode_mimi_offline,
                # Noisy variants are built from the same (trimmed) source as the clean cache.
                load_wav=lambda _path, sample_rate, _pair=pair: load_source_waveform(
                    _pair, sample_rate=sample_rate
                ),
                frame_samples=stream_config.clock.frame_samples,
                sample_rate=stream_config.clock.sample_rate,
                device=device,
            )
            augmented_written += new
            augmented_reused += reused
            for chain in applied:
                augmentation_counts.update(chain)
    if not helper:
        _write_skipped(cache_dir, skipped)
    return {
        "skipped_pairs": len(skipped),
        "skipped_pairs_file": str(cache_dir / SKIPPED_PAIRS_FILE),
        "written": written,
        "reused": hits,
        "cache_hits": hits,
        "cache_misses": misses,
        "pairs": len(pairs),
        "train_pairs": len(train_pairs),
        "validation_pairs": len(validation_pairs),
        "augmented_variants_written": augmented_written,
        "augmented_variants_reused": augmented_reused,
        "augmentations_applied_this_call": dict(sorted(augmentation_counts.items())),
        "cache_dir": str(cache_dir),
    }


def _part_a_index(config: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    path = Path(config["data"]["part_a_manifest"]).expanduser()
    result: dict[str, Mapping[str, Any]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid Part-A JSONL at line {line_number}: {exc}") from exc
            if isinstance(record, Mapping) and isinstance(record.get("id"), str):
                result[record["id"]] = record
    return result


def _span_times(value: Any) -> tuple[float, float] | None:
    if not isinstance(value, Mapping):
        return None
    start = next(
        (value[key] for key in ("start", "start_time", "start_seconds") if key in value),
        None,
    )
    end = next(
        (value[key] for key in ("end", "end_time", "end_seconds") if key in value),
        None,
    )
    if (
        isinstance(start, bool)
        or isinstance(end, bool)
        or not isinstance(start, (int, float))
        or not isinstance(end, (int, float))
    ):
        return None
    start, end = float(start), float(end)
    if start < 0 or end < start:
        return None
    return start, end


def _nested_values(value: Any, wanted_key: str):
    if isinstance(value, Mapping):
        for key, child in value.items():
            if key == wanted_key:
                yield child
            yield from _nested_values(child, wanted_key)
    elif isinstance(value, list):
        for child in value:
            yield from _nested_values(child, wanted_key)


def _hindi_bounds(record: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if record is None:
        return None
    word_groups = list(_nested_values(record, "hi_words"))
    word_spans = [
        times
        for group in word_groups
        if isinstance(group, list)
        for item in group
        if (times := _span_times(item)) is not None
    ]
    if word_spans:
        return {
            "start_seconds": min(span[0] for span in word_spans),
            "end_seconds": max(span[1] for span in word_spans),
            "source": "hi_words",
            "word_count": len(word_spans),
        }

    for key in ("sentence", "sentence_span", "sentence_bounds"):
        for value in _nested_values(record, key):
            if (times := _span_times(value)) is not None:
                return {
                    "start_seconds": times[0],
                    "end_seconds": times[1],
                    "source": key,
                    "word_count": None,
                }
    for value in _nested_values(record, "sentence_start"):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        # Pair sibling sentence_start/sentence_end fields when an explicit
        # sentence span object is unavailable.
        def find_end(node: Any) -> float | None:
            if isinstance(node, Mapping) and "sentence_start" in node:
                end = node.get("sentence_end")
                if isinstance(end, (int, float)) and not isinstance(end, bool):
                    return float(end)
            if isinstance(node, Mapping):
                for child in node.values():
                    found = find_end(child)
                    if found is not None:
                        return found
            elif isinstance(node, list):
                for child in node:
                    found = find_end(child)
                    if found is not None:
                        return found
            return None

        end = find_end(record)
        if end is not None and float(value) >= 0 and end >= float(value):
            return {
                "start_seconds": float(value),
                "end_seconds": end,
                "source": "sentence_start/sentence_end",
                "word_count": None,
            }
    return None


def _inspect_one(
    config: Mapping[str, Any],
    pair: Any,
    loaded: LoadedHibiki,
    stream_config: StreamBuilderConfig,
    part_a_record: Mapping[str, Any] | None,
) -> dict[str, Any]:
    device = resolve_device(str(config["model"].get("device", "auto")))
    source_wave = load_mono_float32_wav(
        pair.source_audio, sample_rate=stream_config.clock.sample_rate
    )
    target_wave = load_target_waveform(pair, sample_rate=stream_config.clock.sample_rate)
    stream = _pair_stream(pair, loaded, stream_config, device)
    _check_context_length(stream, _max_context_frames(config, loaded), pair.pair_id)
    source_duration = source_wave.shape[-1] / stream_config.clock.sample_rate
    target_duration = target_wave.shape[-1] / stream_config.clock.sample_rate
    silence_threshold_dbfs = float(
        config["data"].get("inspection_silence_threshold_dbfs", -60.0)
    )
    if not math.isfinite(silence_threshold_dbfs) or silence_threshold_dbfs >= 0:
        raise ValueError(
            "data.inspection_silence_threshold_dbfs must be finite and below 0 dBFS"
        )
    silence_threshold = 10.0 ** (silence_threshold_dbfs / 20.0)
    target_mono = target_wave[0, 0]
    active_samples = torch.nonzero(target_mono.abs() > silence_threshold)
    first_active_sample = (
        int(active_samples[0].item()) if active_samples.numel() else None
    )
    leading_near_silence = (
        float(first_active_sample / stream_config.clock.sample_rate)
        if first_active_sample is not None
        else target_duration
    )
    aligned_words = [
        {
            "text": word.text,
            "start": word.start,
            "end": word.end,
            "frame_start": word.frame_start,
            "piece_ids": list(word.piece_ids),
        }
        for word in stream.aligned_words
    ]
    result = {
        "pair_id": pair.pair_id,
        "part_a_record_id": pair.part_a_record_id,
        "source": {
            "path": str(pair.source_audio),
            "duration_seconds": source_duration,
            "wav_frames": stream_config.clock.frames_for_samples(
                int(source_wave.shape[-1])
            ),
            "mimi_frames": stream_config.clock.frames_for_samples(
                int(source_wave.shape[-1])
            ),
            "extended_conditioning_frames": stream.total_frames,
            "eos_frame": stream.source_eos_frame,
            "hindi_speech_bounds": _hindi_bounds(part_a_record),
        },
        "target": {
            "path": str(pair.target_audio),
            "duration_seconds": target_duration,
            "wav_frames": stream_config.clock.frames_for_samples(
                int(target_wave.shape[-1])
            ),
            "mimi_frames": stream.target_frames,
            "text": pair.target_text,
            "text_token_count": sum(len(word.piece_ids) for word in stream.aligned_words),
            "text_eos_frame": stream.text_eos_frame,
            "first_word_timestamp_seconds": (
                {"start": pair.target_words[0].start, "end": pair.target_words[0].end}
                if pair.target_words
                else None
            ),
            "last_word_timestamp_seconds": (
                {"start": pair.target_words[-1].start, "end": pair.target_words[-1].end}
                if pair.target_words
                else None
            ),
            "leading_pre_word_seconds": (
                float(pair.target_words[0].start) if pair.target_words else 0.0
            ),
            "leading_near_silence_seconds": leading_near_silence,
            "first_active_sample": first_active_sample,
            "inspection_silence_threshold_dbfs": silence_threshold_dbfs,
            "words": aligned_words,
        },
        "combined_frames": stream.total_frames,
    }
    return result


def inspect_sample(
    config: Mapping[str, Any],
    *,
    pair_id: str | None = None,
    index: int = 0,
    count: int = 1,
    loaded: LoadedHibiki | None = None,
) -> dict[str, Any] | list[dict[str, Any]]:
    """Inspect one pair or a contiguous range, with actual WAV/model timelines."""
    if count <= 0:
        raise ValueError("count must be positive")
    report, _ = validate_training_manifest(config, check_audio=True)
    if report.error_count:
        raise ValueError(
            f"Cannot inspect sample: {report.error_count} invalid row(s) in "
            f"{report.manifest_path}"
        )
    pairs = list(iter_training_pairs(config))
    if not pairs:
        raise ValueError("Training-pair manifest contains no usable pairs")
    if pair_id is not None:
        start_index = next(
            (position for position, item in enumerate(pairs) if item.pair_id == pair_id),
            None,
        )
        if start_index is None:
            raise ValueError(f"No training pair has pair_id {pair_id!r}")
    else:
        if index < 0 or index >= len(pairs):
            raise IndexError(f"Sample index {index} is outside 0..{len(pairs) - 1}")
        start_index = index
    if start_index + count > len(pairs):
        raise ValueError(
            f"Requested contiguous sample range [{start_index}, {start_index + count}) "
            f"exceeds the {len(pairs)} training pair(s)"
        )

    device = resolve_device(str(config["model"].get("device", "auto")))
    loaded = loaded or _load_model(config, device)
    stream_config = _stream_config(config, loaded.lm)
    part_a = _part_a_index(config)
    inspected = [
        _inspect_one(
            config,
            pair,
            loaded,
            stream_config,
            part_a.get(pair.part_a_record_id),
        )
        for pair in pairs[start_index : start_index + count]
    ]
    return inspected[0] if count == 1 else inspected


def write_timeline_svg(
    sample: Mapping[str, Any] | list[Mapping[str, Any]], path: str | Path
) -> Path:
    """Write a dependency-free SVG showing audio, known source speech and words."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    samples = sample if isinstance(sample, list) else [sample]
    duration = max(
        max(
            float(item["source"]["duration_seconds"]),
            float(item["target"]["duration_seconds"]),
        )
        for item in samples
    )
    duration = max(duration, 0.01)
    width, left, right = 1000, 140, 20
    plot_width = width - left - right
    scale = plot_width / duration
    panel_heights = [
        125 + 24 * len(item["target"]["words"]) for item in samples
    ]
    height = sum(panel_heights)
    rows = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        '<style>text{font:14px sans-serif;fill:#222}.bar{stroke:#222;stroke-width:1}</style>',
    ]
    top = 0
    for sample_index, item in enumerate(samples):
        source_duration = float(item["source"]["duration_seconds"])
        target_duration = float(item["target"]["duration_seconds"])
        source_y, target_y = top + 32, top + 72
        rows.append(
            f'<text x="10" y="{top + 18}">Pair {_xml_escape(str(item["pair_id"]))}</text>'
        )
        source_label = "Source"
        if item["source"].get("hindi_speech_bounds"):
            source_label += " / Hindi bounds"
        rows.append(
            f'<text x="10" y="{source_y + 17}">{_xml_escape(source_label)} ({source_duration:.3f}s)</text>'
        )
        rows.append(
            f'<rect class="bar" x="{left}" y="{source_y}" width="{max(1, source_duration * scale):.2f}" height="22" fill="#79b8ff"/>'
        )
        bounds = item["source"].get("hindi_speech_bounds")
        if bounds:
            bx = left + float(bounds["start_seconds"]) * scale
            bw = max(
                1,
                (float(bounds["end_seconds"]) - float(bounds["start_seconds"]))
                * scale,
            )
            rows.append(
                f'<rect x="{bx:.2f}" y="{source_y}" width="{bw:.2f}" height="22" fill="#ff6b6b" fill-opacity="0.72"/>'
            )
        rows.append(
            f'<rect class="bar" x="{left}" y="{target_y}" width="{max(1, target_duration * scale):.2f}" height="22" fill="#ffab70"/>'
        )
        leading = min(
            target_duration,
            float(item["target"].get("leading_near_silence_seconds", 0.0)),
        )
        pre_word = min(
            target_duration,
            float(item["target"].get("leading_pre_word_seconds", 0.0)),
        )
        target_label = f"Target ({target_duration:.3f}s)"
        if leading > 0:
            target_label += f" / near-silent {leading:.3f}s"
        if pre_word > 0:
            target_label += f" / first word at {pre_word:.3f}s"
        rows.append(
            f'<text x="10" y="{target_y + 17}">{_xml_escape(target_label)}</text>'
        )
        if leading > 0:
            rows.append(
                f'<rect x="{left}" y="{target_y}" width="{max(1, leading * scale):.2f}" height="22" fill="#bdbdbd" fill-opacity="0.85"/>'
            )
        for word_index, word in enumerate(item["target"]["words"]):
            y = top + 105 + word_index * 24
            x = left + float(word["start"]) * scale
            word_width = max(1, (float(word["end"]) - float(word["start"])) * scale)
            rows.append(
                f'<text x="10" y="{y + 16}">{_xml_escape(str(word["text"]))}</text>'
            )
            rows.append(
                f'<rect class="bar" x="{x:.2f}" y="{y}" width="{word_width:.2f}" height="18" fill="#9be9a8"/>'
            )
        top += panel_heights[sample_index]
    rows.append("</svg>")
    destination.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return destination


def _xml_escape(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def write_dataset_audit(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the training manifest and persist its JSON audit report."""
    report, part_a_index = validate_training_manifest(config, check_audio=True)
    summary = manifest_summary(report)
    summary["part_a_revision"] = config["data"].get("part_a_revision")
    summary["part_a_records_in_reference"] = len(part_a_index)
    summary["entries"] = [
        {
            "line_number": entry.line_number,
            "pair_id": entry.pair_id,
            "valid": entry.valid,
            "errors": list(entry.errors),
            "warnings": list(entry.warnings),
            "source_audio": (
                {
                    "path": str(entry.source_audio.path),
                    "duration_seconds": entry.source_audio.duration_seconds,
                    "sample_rate": entry.source_audio.sample_rate,
                    "channels": entry.source_audio.channels,
                    "subtype": entry.source_audio.subtype,
                    "frames": entry.source_audio.frames,
                    "sample_count": entry.source_audio.sample_count,
                    "finite": entry.source_audio.finite,
                    "rms": entry.source_audio.rms,
                    "peak": entry.source_audio.peak,
                    "clipped_samples": entry.source_audio.clipped_samples,
                }
                if entry.source_audio
                else None
            ),
            "target_audio": (
                {
                    "path": str(entry.target_audio.path),
                    "duration_seconds": entry.target_audio.duration_seconds,
                    "sample_rate": entry.target_audio.sample_rate,
                    "channels": entry.target_audio.channels,
                    "subtype": entry.target_audio.subtype,
                    "frames": entry.target_audio.frames,
                    "sample_count": entry.target_audio.sample_count,
                    "finite": entry.target_audio.finite,
                    "rms": entry.target_audio.rms,
                    "peak": entry.target_audio.peak,
                    "clipped_samples": entry.target_audio.clipped_samples,
                }
                if entry.target_audio
                else None
            ),
        }
        for entry in report.entries
    ]
    audit_path = _output_dir(config) / "audit" / "dataset_audit.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    summary["audit_path"] = str(audit_path)
    return summary
