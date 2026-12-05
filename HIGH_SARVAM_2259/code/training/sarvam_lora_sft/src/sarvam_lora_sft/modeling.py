"""Pinned Hibiki-Zero model loading and global LM LoRA helpers.

The Moshi imports are intentionally lazy: most users of this package and the
CPU-only tests do not have the optional ``moshi`` distribution installed.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import inspect
import json
import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HIBIKI_ZERO_REPO = "kyutai/hibiki-zero-3b-pytorch-bf16"
HIBIKI_ZERO_SOURCE_COMMIT = "871e89d078202c7d9d18d0924bd76cf161cd6606"
SUPPORT_ASSETS_REVISION = "23b3e0b41782026c81dd5283a034107b01f9e513"
MOSHI_VERSION = "0.2.13"

DEFAULT_LORA_RANK = 32
DEFAULT_LORA_SCALING = 2.0
_LOCAL_ASSET_KEYS = (
    "moshi_weights",
    "mimi_weights",
    "tokenizer",
    "config_path",
)
_ADAPTER_SUFFIXES = (".lora_A.weight", ".lora_B.weight")


@dataclass(frozen=True)
class AssetValidationReport:
    """Which expected Hibiki/Mimi/tokenizer properties were actually inspected."""

    verified: Mapping[str, tuple[str, ...]]
    unverified: tuple[str, ...]
    observed_tokenizer_ids: Mapping[str, int]
    stream_builder_config: Mapping[str, int]


@dataclass
class LoadedHibiki:
    """The separately loaded LM, Mimi encoder, tokenizer, and checkpoint info."""

    checkpoint_info: Any
    lm: Any
    mimi: Any
    tokenizer: Any
    config_path: Path | None = None
    asset_validation: AssetValidationReport | None = None

    def eval(self) -> "LoadedHibiki":
        self.lm.eval()
        self.mimi.eval()
        return self


@dataclass(frozen=True)
class LoraModuleInfo:
    """Stable, serialization-friendly description of one adapted Linear."""

    name: str
    in_features: int
    out_features: int
    rank: int
    scaling: float


_EXPECTED_ASSET_VALUES: dict[str, int | float] = {
    "n_q": 32,
    "dep_q": 16,
    "card": 2048,
    "text_card": 48000,
    "temporal_layers": 28,
    "temporal_heads": 16,
    "depth_layers": 6,
    "depth_heads": 16,
    "temporal_dim": 2048,
    "depth_dim": 1024,
    "output_codebooks": 16,
    "context": 3000,
    "existing_text_padding_id": 3,
    "existing_text_end_padding_id": 0,
    "zero_token_id": -1,
    "delays.length": 33,
    "target_audio_delays.max": 2,
    "mimi.sample_rate": 24000,
    "mimi.frame_rate": 12.5,
    "mimi.codebooks": 16,
    "mimi.cardinality": 2048,
    "tokenizer.piece_size": 48000,
}


def _flatten_config(
    value: Any, path: tuple[str, ...] = ()
) -> list[tuple[tuple[str, ...], Any]]:
    if isinstance(value, Mapping):
        return [
            item
            for key, child in value.items()
            for item in _flatten_config(child, path + (str(key).lower(),))
        ]
    return [(path, value)]


def _config_field_for_path(path: tuple[str, ...]) -> str | None:
    if not path or "mimi" in path:
        return None
    key = path[-1]
    parent = path[-2] if len(path) > 1 else ""
    scalar_fields = {
        "n_q": {"n_q"},
        "dep_q": {"dep_q"},
        "card": {"card"},
        "text_card": {"text_card"},
        "context": {"context"},
        "existing_text_padding_id": {"existing_text_padding_id"},
        "existing_text_end_padding_id": {"existing_text_end_padding_id"},
        "zero_token_id": {"zero_token_id"},
        "output_codebooks": {
            "output_codebooks",
            "n_output_codebooks",
            "target_codebooks",
            "audio_output_codebooks",
        },
    }
    for field, aliases in scalar_fields.items():
        if key in aliases:
            return field

    layer_aliases = {"num_layers", "n_layers", "layers"}
    dim_aliases = {"dim", "dimension", "d_model", "model_dim", "hidden_size"}
    temporal_context = {
        "temporal",
        "transformer",
        "temporal_transformer",
        "main_transformer",
    }
    depth_context = {"depth", "depformer", "depth_transformer", "depthformer"}

    if key in {"temporal_layers", "n_temporal_layers", "num_temporal_layers"}:
        return "temporal_layers"
    if key in {
        "depth_layers",
        "n_depth_layers",
        "num_depth_layers",
        "dep_layers",
        "depformer_num_layers",
    }:
        return "depth_layers"
    if key in {"temporal_dim", "temporal_model_dim"}:
        return "temporal_dim"
    if key in {"depth_dim", "dep_dim", "depth_model_dim", "depformer_dim"}:
        return "depth_dim"
    if key in {"temporal_heads", "n_temporal_heads", "temporal_num_heads"}:
        return "temporal_heads"
    if key in {
        "depth_heads",
        "n_depth_heads",
        "depth_num_heads",
        "depformer_num_heads",
    }:
        return "depth_heads"
    if (parent in temporal_context or len(path) == 1) and key in layer_aliases:
        return "temporal_layers"
    if parent in depth_context and key in layer_aliases:
        return "depth_layers"
    if (parent in temporal_context or len(path) == 1) and key in dim_aliases:
        return "temporal_dim"
    if parent in depth_context and key in dim_aliases:
        return "depth_dim"
    if (parent in temporal_context or len(path) == 1) and key == "num_heads":
        return "temporal_heads"
    if parent in depth_context and key == "num_heads":
        return "depth_heads"
    return None


def _matches_expected(actual: Any, expected: int | float) -> bool:
    if isinstance(actual, bool) or not isinstance(actual, numbers.Real):
        return False
    if isinstance(expected, float):
        return math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=1e-6)
    return int(actual) == expected and float(actual) == float(expected)


def _record_asset_check(
    verified: dict[str, list[str]],
    field: str,
    actual: Any,
    source: str,
) -> None:
    expected = _EXPECTED_ASSET_VALUES[field]
    if not _matches_expected(actual, expected):
        raise ValueError(
            f"Hibiki asset validation failed for {field} from {source}: "
            f"expected {expected}, found {actual!r}."
        )
    verified.setdefault(field, []).append(source)


def _safe_numeric_attribute(obj: Any, name: str) -> Any | None:
    try:
        value = getattr(obj, name, None)
    except Exception:
        return None
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return value
    return None


def validate_loaded_hibiki_assets(loaded: LoadedHibiki) -> AssetValidationReport:
    """Validate available local config/model properties without guessing internals.

    Missing or unreadable properties are listed as unverified. Any available
    property that contradicts the expected architecture raises ``ValueError``.
    """
    verified: dict[str, list[str]] = {}
    observed_tokenizer_ids: dict[str, int] = {}
    unverified_tokenizer_ids: list[str] = []

    # Only inspect direct, explicitly named scalar fields on the public LM object.
    for field in ("n_q", "dep_q", "card", "text_card"):
        value = _safe_numeric_attribute(loaded.lm, field)
        if value is not None:
            _record_asset_check(verified, field, value, f"lm.{field}")
    for field in (
        "context",
        "existing_text_padding_id",
        "existing_text_end_padding_id",
        "zero_token_id",
    ):
        value = _safe_numeric_attribute(loaded.lm, field)
        if value is not None:
            _record_asset_check(verified, field, value, f"lm.{field}")
    for attr in ("output_codebooks", "n_output_codebooks", "target_codebooks"):
        value = _safe_numeric_attribute(loaded.lm, attr)
        if value is not None:
            _record_asset_check(verified, "output_codebooks", value, f"lm.{attr}")

    # The HF config path is an explicit CheckpointInfo override. Read JSON only;
    # do not infer undocumented object layouts or parse arbitrary config formats.
    if loaded.config_path is not None:
        try:
            config = json.loads(loaded.config_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            config = None
        if isinstance(config, Mapping):
            for path, value in _flatten_config(config):
                if path and path[-1] == "delays" and "mimi" not in path:
                    source = "config." + ".".join(path)
                    if not isinstance(value, (list, tuple)):
                        raise ValueError(
                            f"Hibiki asset validation failed for delays from {source}: "
                            "expected a list/tuple."
                        )
                    _record_asset_check(
                        verified, "delays.length", len(value), source
                    )
                    target_delays = value[1:17]
                    if not target_delays or any(
                        isinstance(item, bool) or not isinstance(item, numbers.Real)
                        for item in target_delays
                    ):
                        raise ValueError(
                            f"Hibiki asset validation failed for target audio delays "
                            f"from {source}: expected numeric delays at indexes 1:17."
                        )
                    _record_asset_check(
                        verified,
                        "target_audio_delays.max",
                        max(target_delays),
                        source + "[1:17]",
                    )
                    continue
                field = _config_field_for_path(path)
                if field is None:
                    continue
                if field in {"temporal_layers", "depth_layers"} and isinstance(
                    value, (list, tuple)
                ):
                    value = len(value)
                if isinstance(value, bool) or not isinstance(value, numbers.Real):
                    raise ValueError(
                        f"Hibiki asset validation failed for {field} from "
                        f"config.{'.'.join(path)}: expected a numeric value, "
                        f"found {value!r}."
                    )
                _record_asset_check(
                    verified,
                    field,
                    value,
                    "config." + ".".join(path),
                )

    # These two are the pinned Moshi 0.2.13 StreamBuilderConfig defaults. If
    # neither the loaded LM nor config supplied a value, report the resolved
    # default explicitly rather than silently treating it as a model value.
    for field, default in (
        ("existing_text_padding_id", 3),
        ("existing_text_end_padding_id", 0),
    ):
        if field not in verified:
            _record_asset_check(
                verified,
                field,
                default,
                f"moshi=={MOSHI_VERSION} default (config omitted)",
            )

    for attr in ("sample_rate",):
        value = _safe_numeric_attribute(loaded.mimi, attr)
        if value is not None:
            _record_asset_check(verified, "mimi.sample_rate", value, f"mimi.{attr}")
    for attr in ("frame_rate",):
        value = _safe_numeric_attribute(loaded.mimi, attr)
        if value is not None:
            _record_asset_check(verified, "mimi.frame_rate", value, f"mimi.{attr}")
    for attr in ("num_codebooks", "n_q", "codebook_count", "codebooks"):
        try:
            value = getattr(loaded.mimi, attr, None)
        except Exception:
            value = None
        if isinstance(value, numbers.Real) and not isinstance(value, bool):
            _record_asset_check(verified, "mimi.codebooks", value, f"mimi.{attr}")
        elif attr == "codebooks" and value is not None:
            try:
                count = len(value)
            except Exception:
                continue
            _record_asset_check(
                verified, "mimi.codebooks", count, "len(mimi.codebooks)"
            )
    cardinality = _safe_numeric_attribute(loaded.mimi, "cardinality")
    if cardinality is not None:
        _record_asset_check(
            verified, "mimi.cardinality", cardinality, "mimi.cardinality"
        )

    tokenizer_piece_size: int | None = None
    try:
        get_piece_size = getattr(loaded.tokenizer, "get_piece_size", None)
        piece_size = get_piece_size() if callable(get_piece_size) else None
    except Exception:
        piece_size = None
    if isinstance(piece_size, numbers.Real) and not isinstance(piece_size, bool):
        tokenizer_piece_size = int(piece_size)
        _record_asset_check(
            verified, "tokenizer.piece_size", piece_size, "tokenizer.get_piece_size()"
        )

    for name in ("eos_id", "pad_id"):
        report_name = f"tokenizer.{name}"
        try:
            member = getattr(loaded.tokenizer, name, None)
            value = member() if callable(member) else member
        except Exception:
            value = None
        if isinstance(value, numbers.Integral) and not isinstance(value, bool):
            observed_tokenizer_ids[name] = int(value)
            if value < 0 or tokenizer_piece_size is None:
                unverified_tokenizer_ids.append(report_name)
                continue
            if value >= tokenizer_piece_size:
                raise ValueError(
                    f"Tokenizer {name} {value} is outside its vocabulary "
                    f"of {tokenizer_piece_size} pieces."
                )
            verified.setdefault(report_name, []).append(
                f"tokenizer.{name}() in [0, {tokenizer_piece_size})"
            )
        else:
            unverified_tokenizer_ids.append(report_name)

    unverified = tuple(
        [
            field
            for field in _EXPECTED_ASSET_VALUES
            if field not in verified
        ]
        + unverified_tokenizer_ids
    )
    return AssetValidationReport(
        verified={field: tuple(sources) for field, sources in verified.items()},
        unverified=unverified,
        observed_tokenizer_ids=observed_tokenizer_ids,
        stream_builder_config={
            field: int(_EXPECTED_ASSET_VALUES[field])
            for field in (
                "context",
                "existing_text_padding_id",
                "existing_text_end_padding_id",
                "zero_token_id",
            )
            if field in verified
        },
    )


def _import_moshi_api() -> Any:
    """Import the exact supported Moshi API or fail with an actionable error."""
    try:
        version = importlib.metadata.version("moshi")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            f"Moshi {MOSHI_VERSION} is required to load Hibiki-Zero; "
            "install the pinned training environment first."
        ) from exc
    if version != MOSHI_VERSION:
        raise RuntimeError(
            f"Expected moshi=={MOSHI_VERSION}, found moshi=={version}. "
            "Refusing to use an unverified loader/LoRA API."
        )

    loaders = importlib.import_module("moshi.models.loaders")
    if not hasattr(loaders, "CheckpointInfo") or not hasattr(
        loaders, "get_lora_moshi"
    ):
        raise RuntimeError(
            "The installed Moshi package does not expose the verified "
            "CheckpointInfo/get_lora_moshi API."
        )
    return loaders


def _clear_empty_conditioning(lm: Any) -> None:
    """Remove empty condition fusers that Moshi would otherwise assert on.

    The pinned Hibiki config contains an empty ``fuser`` object and empty
    conditioners. Moshi's loader still instantiates module objects for them,
    while ``LMModel.forward`` requires ``fuser is None`` when it receives no
    condition tensors. Clearing only provably-empty objects preserves real
    conditioning and makes the no-condition training path valid.
    """
    fuser = getattr(lm, "fuser", None)
    if fuser is not None:
        has_conditions = getattr(fuser, "has_conditions", None)
        if has_conditions is None:
            has_conditions = bool(getattr(fuser, "cond2fuse", None))
        if not has_conditions:
            lm.fuser = None
    provider = getattr(lm, "condition_provider", None)
    if provider is not None:
        conditioners = getattr(provider, "conditioners", None)
        if conditioners is not None and len(conditioners) == 0:
            lm.condition_provider = None


def _validate_local_overrides(
    local_overrides: Mapping[str, str | Path],
) -> dict[str, Path]:
    """Require all model assets locally so loading cannot fall back to HF."""
    unsupported = sorted(set(local_overrides) - set(_LOCAL_ASSET_KEYS))
    if unsupported:
        raise ValueError(
            "Unsupported local Moshi override(s): " + ", ".join(unsupported)
        )
    missing = [key for key in _LOCAL_ASSET_KEYS if key not in local_overrides]
    if missing:
        raise ValueError(
            "Offline loading requires local overrides for: " + ", ".join(missing)
        )

    resolved: dict[str, Path] = {}
    for key, value in local_overrides.items():
        path = Path(value).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Local Moshi asset for {key!r} not found: {path}")
        resolved[key] = path.resolve()
    return resolved


def _get_adapter_matrices(module: Any) -> tuple[Any, Any] | None:
    """Return A/B linear modules when ``module`` has the Moshi LoRA shape."""
    a = getattr(module, "lora_A", None)
    b = getattr(module, "lora_B", None)
    if (
        a is not None
        and b is not None
        and getattr(a, "weight", None) is not None
        and getattr(b, "weight", None) is not None
    ):
        return a, b
    return None


def _lora_modules(module: Any) -> list[tuple[str, Any, Any, Any]]:
    found = []
    for name, child in module.named_modules():
        matrices = _get_adapter_matrices(child)
        if matrices is not None:
            found.append((name, child, matrices[0], matrices[1]))
    return found


def _set_lora_b_to_zero(module: Any) -> None:
    import torch

    with torch.no_grad():
        for _, _, _, lora_b in _lora_modules(module):
            lora_b.weight.zero_()
            if getattr(lora_b, "bias", None) is not None:
                lora_b.bias.zero_()


def _cast_lora_adapters(module: Any, dtype: Any) -> None:
    """Cast only trainable LoRA A/B weights, leaving the frozen base untouched.

    Moshi 0.2.13's `get_lora_moshi` ignores its `dtype` argument when creating
    fresh adapters (`lora_weights=None`), so the adapters otherwise inherit the
    BF16 base dtype. The project deliberately trains FP32 adapters over the
    frozen BF16 LM.
    """
    import torch

    with torch.no_grad():
        for _, _, lora_a, lora_b in _lora_modules(module):
            for factor in (lora_a, lora_b):
                factor.weight.data = factor.weight.data.to(dtype=dtype)
                if getattr(factor, "bias", None) is not None:
                    factor.bias.data = factor.bias.data.to(dtype=dtype)


def _call_get_lora_moshi(
    get_lora_moshi: Any,
    lm: Any,
    rank: int,
    scaling: float,
    device: Any,
    dtype: Any,
) -> Any:
    """Call Moshi's constructor using the names supported by its signature."""
    try:
        signature = inspect.signature(get_lora_moshi)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Cannot inspect Moshi get_lora_moshi signature.") from exc

    params = signature.parameters
    accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    kwargs: dict[str, Any] = {}
    if "lora_weights" in params:
        kwargs["lora_weights"] = None
    elif accepts_kwargs:
        kwargs["lora_weights"] = None
    else:
        raise RuntimeError(
            "Moshi get_lora_moshi does not support fresh adapters "
            "(lora_weights=None)."
        )

    rank_name = next((key for key in ("lora_rank", "rank") if key in params), None)
    if rank_name is None:
        if accepts_kwargs:
            rank_name = "lora_rank"
        else:
            raise RuntimeError("Moshi get_lora_moshi has no supported rank argument.")
    kwargs[rank_name] = rank

    if "lora_scaling" in params or "scaling" in params:
        scaling_name = "lora_scaling" if "lora_scaling" in params else "scaling"
        kwargs[scaling_name] = scaling
    elif "lora_alpha" in params or "alpha" in params:
        alpha_name = "lora_alpha" if "lora_alpha" in params else "alpha"
        # Moshi's alpha-based LoRA layers use alpha / rank as the multiplier.
        kwargs[alpha_name] = scaling * rank
    elif accepts_kwargs:
        kwargs["lora_alpha"] = scaling * rank
    else:
        raise RuntimeError(
            "Moshi get_lora_moshi has no supported scaling/alpha argument."
        )

    for name, value in (("device", device), ("dtype", dtype)):
        if name in params or accepts_kwargs:
            kwargs[name] = value
        else:
            raise RuntimeError(
                f"Moshi get_lora_moshi does not expose the required {name!r} argument."
            )
    # Fused LoRA changes the base forward path and is not appropriate during
    # adapter training. Only pass this option when the pinned API exposes it.
    if "fuse_lora" in params:
        kwargs["fuse_lora"] = False

    # The upstream helper accepts the LM as its first positional argument.
    return get_lora_moshi(lm, **kwargs)


def _linear_count(module: Any) -> int:
    import torch.nn as nn

    return sum(isinstance(child, nn.Linear) for child in module.modules())


def describe_lora_modules(module: Any) -> list[LoraModuleInfo]:
    """Enumerate every inserted LoRA wrapper and its actual dimensions/scale."""
    descriptions: list[LoraModuleInfo] = []
    for name, child, lora_a, lora_b in _lora_modules(module):
        a_weight, b_weight = lora_a.weight, lora_b.weight
        rank = int(a_weight.shape[0])
        scaling = getattr(child, "scaling", None)
        if scaling is None:
            scaling = getattr(child, "lora_scaling", None)
        if scaling is None:
            alpha = getattr(child, "lora_alpha", None)
            if alpha is None:
                raise ValueError(
                    f"Cannot determine the actual LoRA scaling for {name!r}."
                )
            scaling = float(alpha) / rank
        descriptions.append(
            LoraModuleInfo(
                name=name,
                in_features=int(a_weight.shape[1]),
                out_features=int(b_weight.shape[0]),
                rank=rank,
                scaling=float(scaling),
            )
        )
    return descriptions


def _base_linear(wrapper: Any) -> Any:
    frozen_weight = getattr(wrapper, "frozen_W", None)
    if frozen_weight is not None:
        return frozen_weight
    for attr in ("linear", "base_layer", "original_linear", "base"):
        candidate = getattr(wrapper, attr, None)
        if candidate is not None and hasattr(candidate, "weight"):
            return candidate
    raise ValueError(
        f"Cannot find the original Linear module on {type(wrapper).__name__}."
    )


def _base_weight(base: Any) -> Any:
    return getattr(base, "weight", base)


def _run_base_linear(wrapper: Any, base: Any, inputs: Any) -> Any:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if isinstance(base, nn.Module):
        return base(inputs)
    if isinstance(base, torch.Tensor):
        bias = getattr(wrapper, "frozen_b", None)
        if bias is None:
            bias = getattr(wrapper, "frozen_bias", None)
        return F.linear(inputs, base, bias)
    raise TypeError(
        f"Unsupported frozen base representation on {type(wrapper).__name__}."
    )


def assert_zero_update_parity(module: Any) -> None:
    """Check each fresh wrapper equals its retained base Linear at initialization."""
    import torch

    wrappers = _lora_modules(module)
    if not wrappers:
        raise AssertionError("No LoRA wrappers were found.")
    for name, wrapper, lora_a, _ in wrappers:
        base = _base_linear(wrapper)
        was_training = wrapper.training
        wrapper.eval()
        try:
            base_weight = _base_weight(base)
            device = base_weight.device
            dtype = base_weight.dtype
            sample = torch.randn(
                2,
                int(lora_a.weight.shape[1]),
                device=device,
                dtype=dtype,
            )
            adapter_dtype = lora_a.weight.dtype
            mixed_autocast = adapter_dtype != dtype
            if mixed_autocast and not (
                dtype == torch.bfloat16 and adapter_dtype == torch.float32
            ):
                raise AssertionError(
                    f"Unsupported mixed precision for LoRA module {name!r}: "
                    f"base={dtype}, adapter={adapter_dtype}."
                )
            with torch.no_grad():
                if mixed_autocast:
                    with torch.autocast(
                        device_type=device.type,
                        dtype=torch.bfloat16,
                        enabled=True,
                    ):
                        expected = _run_base_linear(wrapper, base, sample)
                        actual = wrapper(sample)
                else:
                    expected = _run_base_linear(wrapper, base, sample)
                    actual = wrapper(sample)
            if dtype == torch.bfloat16:
                rtol, atol = 2e-2, 2e-2
            elif dtype in (torch.float16,):
                rtol, atol = 2e-3, 2e-3
            else:
                rtol, atol = 1e-5, 1e-6
            try:
                torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
            except AssertionError as exc:
                raise AssertionError(
                    f"Zero-update parity failed for LoRA module {name!r}."
                ) from exc
        finally:
            wrapper.train(was_training)


def _named_parameters(model: Any):
    if isinstance(model, LoadedHibiki):
        yield from (
            (f"lm.{name}", parameter)
            for name, parameter in model.lm.named_parameters()
        )
        yield from (
            (f"mimi.{name}", parameter)
            for name, parameter in model.mimi.named_parameters()
        )
        return
    yield from model.named_parameters()


def _adapter_state_target(model: Any) -> Any:
    return model.lm if isinstance(model, LoadedHibiki) else model


def freeze_non_adapter_parameters(model: Any) -> None:
    """Freeze every parameter except A/B adapters; always freeze Mimi."""
    for name, parameter in _named_parameters(model):
        parameter.requires_grad_(name.endswith(_ADAPTER_SUFFIXES))
    if isinstance(model, LoadedHibiki):
        model.mimi.eval()
        for parameter in model.mimi.parameters():
            parameter.requires_grad_(False)
    assert_adapter_only_trainable(model)


def assert_adapter_only_trainable(model: Any) -> None:
    trainable = [
        name for name, parameter in _named_parameters(model) if parameter.requires_grad
    ]
    if not trainable:
        raise AssertionError("The model has no trainable LoRA adapter parameters.")
    unexpected = [name for name in trainable if not name.endswith(_ADAPTER_SUFFIXES)]
    if unexpected:
        raise AssertionError(
            "Non-adapter parameters are trainable: " + ", ".join(unexpected[:10])
        )
    for required_suffix in _ADAPTER_SUFFIXES:
        if not any(name.endswith(required_suffix) for name in trainable):
            raise AssertionError(f"No trainable parameter ends in {required_suffix!r}.")


def assert_base_grad_absent(model: Any) -> None:
    """Assert that frozen base parameters have not received gradients."""
    offenders = [
        name
        for name, parameter in _named_parameters(model)
        if not name.endswith(_ADAPTER_SUFFIXES) and parameter.grad is not None
    ]
    if offenders:
        raise AssertionError(
            "Frozen base parameters have gradients: " + ", ".join(offenders[:10])
        )


def adapter_state_dict(model: Any) -> dict[str, Any]:
    """Return detached CPU tensors for only compatible LoRA A/B state keys."""
    state = _adapter_state_target(model).state_dict()
    adapters = {
        name: tensor.detach().cpu().clone()
        for name, tensor in state.items()
        if name.endswith(_ADAPTER_SUFFIXES)
    }
    if not adapters:
        raise ValueError("No LoRA adapter tensors found in the model state.")
    return adapters


def load_adapter_state_dict(
    model: Any, state: Mapping[str, Any], *, strict: bool = True
) -> None:
    """Load an adapter-only state dict without touching base-model keys."""
    invalid = [key for key in state if not key.endswith(_ADAPTER_SUFFIXES)]
    if invalid:
        raise ValueError(
            "Adapter state contains non-LoRA keys: " + ", ".join(invalid[:10])
        )

    target = _adapter_state_target(model)
    expected = {
        name
        for name, _ in target.named_parameters()
        if name.endswith(_ADAPTER_SUFFIXES)
    }
    actual = set(state)
    if strict and expected != actual:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        raise ValueError(
            f"Adapter state keys do not match (missing={missing[:10]}, "
            f"unexpected={unexpected[:10]})."
        )
    result = target.load_state_dict(dict(state), strict=False)
    if strict:
        unexpected_result = [
            key for key in result.unexpected_keys if key.endswith(_ADAPTER_SUFFIXES)
        ]
        if unexpected_result:
            raise ValueError(
                "Unexpected adapter keys: " + ", ".join(unexpected_result[:10])
            )


def insert_global_lora(
    model: Any,
    *,
    rank: int = DEFAULT_LORA_RANK,
    scaling: float = DEFAULT_LORA_SCALING,
    lora_api: Any | None = None,
    device: Any | None = None,
    adapter_dtype: Any | None = None,
) -> Any:
    """Adapt every ``nn.Linear`` in the LM and freeze all non-adapter parameters.

    The checkpoint is expected to have been loaded before this call. This order is
    important for Moshi's fused attention checkpoint keys and their load hooks.
    """
    if rank <= 0:
        raise ValueError("LoRA rank must be a positive integer.")
    if scaling <= 0:
        raise ValueError("LoRA scaling must be positive.")

    if lora_api is None:
        lora_api = _import_moshi_api()
    constructor = getattr(lora_api, "get_lora_moshi", None)
    if constructor is None:
        raise RuntimeError("Moshi LoRA API has no get_lora_moshi function.")

    lm = getattr(model, "lm", model)
    before = _linear_count(lm)
    if before == 0:
        raise ValueError("The language model contains no nn.Linear modules.")

    import torch

    first_parameter = next(lm.parameters(), None)
    if first_parameter is None:
        raise ValueError("The language model has no parameters.")
    device = torch.device(device) if device is not None else first_parameter.device
    import torch.nn as nn

    base_dtypes = {
        child.weight.dtype
        for child in lm.modules()
        if isinstance(child, nn.Linear)
    }
    if len(base_dtypes) != 1:
        raise ValueError(
            "Global LoRA insertion requires a consistent dtype across LM Linear "
            f"weights; found {sorted(map(str, base_dtypes))}."
        )
    base_dtype = next(iter(base_dtypes))
    adapter_dtype = adapter_dtype if adapter_dtype is not None else base_dtype
    if adapter_dtype != base_dtype and not (
        base_dtype == torch.bfloat16 and adapter_dtype == torch.float32
    ):
        raise ValueError(
            "LoRA adapter dtype must match the LM base dtype, except FP32 adapters "
            "over BF16 base weights, which use BF16 autocast."
        )
    adapted = _call_get_lora_moshi(
        constructor, lm, rank, scaling, device=device, dtype=adapter_dtype
    )
    # Moshi may mutate in place and return None, return the LM, or return a wrapper.
    if adapted is not None and adapted is not lm:
        adapted_lm = getattr(adapted, "lm", adapted)
        if adapted_lm is not lm:
            if isinstance(model, LoadedHibiki) or hasattr(model, "lm"):
                model.lm = adapted_lm
                lm = adapted_lm
            else:
                model = adapted_lm
                lm = adapted_lm

    # Moshi 0.2.13 ignores `dtype` for fresh adapters, so normalize them
    # explicitly before checking their dtype below.
    _cast_lora_adapters(lm, adapter_dtype)
    wrappers = _lora_modules(lm)
    if len(wrappers) != before:
        raise RuntimeError(
            "Global LoRA insertion did not adapt every LM Linear: "
            f"found {len(wrappers)} wrappers for {before} Linear modules."
        )
    for name, wrapper, lora_a, lora_b in wrappers:
        retained_base_weight = _base_weight(_base_linear(wrapper))
        if retained_base_weight.dtype != base_dtype:
            raise RuntimeError(
                f"LoRA insertion changed the frozen base dtype for {name!r}: "
                f"expected {base_dtype}, found {retained_base_weight.dtype}."
            )
        if (
            lora_a.weight.dtype != adapter_dtype
            or lora_b.weight.dtype != adapter_dtype
        ):
            raise RuntimeError(
                f"LoRA factors for {name!r} do not use requested adapter dtype "
                f"{adapter_dtype}."
            )

    # The upstream LoRALinear initializes A and B randomly; a zero B guarantees
    # the first forward pass is exactly the pretrained model's function.
    _set_lora_b_to_zero(lm)
    inventory = describe_lora_modules(lm)
    if any(item.rank != rank for item in inventory):
        raise RuntimeError("Moshi inserted LoRA modules with an unexpected rank.")
    if any(abs(item.scaling - scaling) > 1e-8 for item in inventory):
        raise RuntimeError("Moshi inserted LoRA modules with unexpected scaling.")

    if hasattr(model, "eval"):
        model.eval()
    else:
        lm.eval()
    freeze_non_adapter_parameters(model)
    if isinstance(model, LoadedHibiki):
        model.mimi.eval()
    assert_zero_update_parity(lm)
    return model


def load_hibiki_zero_model(
    *,
    local_overrides: Mapping[str, str | Path],
    base_checkpoint_repo: str = HIBIKI_ZERO_REPO,
    base_checkpoint_revision: str = SUPPORT_ASSETS_REVISION,
    device: str = "cuda",
    dtype: Any | str | None = None,
    adapter_dtype: Any | str | None = None,
    lora_dtype: Any | str | None = None,
    rank: int = DEFAULT_LORA_RANK,
    scaling: float = DEFAULT_LORA_SCALING,
    moshi_api: tuple[Any, Any] | None = None,
) -> LoadedHibiki:
    """Load compatible Hibiki-Zero assets locally and attach global LoRA.

    ``local_overrides`` must provide local paths for ``moshi_weights``,
    ``mimi_weights``, ``tokenizer`` and ``config_path``. The repo/revision identify
    the selected base checkpoint; all required files are overridden with local
    paths, so checkpoint downloads and HF credential/network access are avoided.
    LoRA factors default to FP32; FP32 adapters over BF16 frozen weights use BF16
    autocast for parity.
    A real H100 training/numerical check remains pending. ``lora_dtype`` is
    accepted as a backwards-compatible alias for ``adapter_dtype``.
    """
    if moshi_api is None:
        loaders = _import_moshi_api()
        lora_api = loaders
    else:
        loaders, lora_api = moshi_api

    overrides = _validate_local_overrides(local_overrides)
    import torch

    if isinstance(dtype, str):
        try:
            dtype = getattr(torch, dtype)
        except AttributeError as exc:
            raise ValueError(f"Unsupported torch dtype name: {dtype!r}") from exc
    if dtype is None:
        dtype = torch.bfloat16
    if lora_dtype is not None:
        if adapter_dtype is not None:
            raise ValueError("Pass adapter_dtype, not both adapter_dtype and lora_dtype.")
        adapter_dtype = lora_dtype
    if isinstance(adapter_dtype, str):
        try:
            adapter_dtype = getattr(torch, adapter_dtype)
        except AttributeError as exc:
            raise ValueError(
                f"Unsupported torch adapter dtype name: {adapter_dtype!r}"
            ) from exc

    if not base_checkpoint_repo or not base_checkpoint_repo.strip():
        raise ValueError("base_checkpoint_repo must be a non-empty repository ID.")
    if not base_checkpoint_revision or not base_checkpoint_revision.strip():
        raise ValueError("base_checkpoint_revision must be a non-empty revision.")
    checkpoint_info = loaders.CheckpointInfo.from_hf_repo(
        base_checkpoint_repo,
        revision=base_checkpoint_revision,
        **overrides,
    )
    # In Moshi 0.2.13 get_moshi returns the LM itself. Mimi and tokenizer are
    # intentionally loaded through their separate CheckpointInfo methods.
    lm = checkpoint_info.get_moshi(device=torch.device(device), dtype=dtype)
    _clear_empty_conditioning(lm)
    mimi = checkpoint_info.get_mimi(device=torch.device(device))
    tokenizer = checkpoint_info.get_text_tokenizer()
    loaded = LoadedHibiki(
        checkpoint_info=checkpoint_info,
        lm=lm,
        mimi=mimi,
        tokenizer=tokenizer,
        config_path=Path(overrides["config_path"]),
    )
    loaded.eval()
    loaded.asset_validation = validate_loaded_hibiki_assets(loaded)
    if adapter_dtype is None:
        adapter_dtype = torch.float32
    loaded = insert_global_lora(
        loaded,
        rank=rank,
        scaling=scaling,
        lora_api=lora_api,
        device=torch.device(device),
        adapter_dtype=adapter_dtype,
    )
    if any(parameter.requires_grad for parameter in loaded.mimi.parameters()):
        raise AssertionError("Mimi parameters must remain frozen.")
    return loaded
