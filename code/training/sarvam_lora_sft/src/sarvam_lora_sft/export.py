"""Merge a trained LoRA checkpoint into one ``model.safetensors`` for inference.

Training produces the unchanged base model plus a LoRA adapter. The streaming
server should load a single plain checkpoint, exactly like the base model, so
this tool folds the adapter into the base weights:

    W' = W + scaling * B @ A        for every LoRA-wrapped Linear

and saves the whole LM state dict in BF16 (the base dtype). The base model file
and the adapter file are only read, never modified.

With ``verify=True`` (the default) the exported file is loaded again through
Moshi's own loader and a forward pass on random tokens is compared with the
in-memory merged model; a mismatch raises instead of producing a bad file.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import torch

from .modeling import LoadedHibiki, _clear_empty_conditioning, load_adapter_state_dict


def merge_lora_into_base(lm: Any, base_dtype: torch.dtype = torch.bfloat16) -> Any:
    """Replace every LoRALinear by a plain Linear holding W + s*B@A (FP32 math)."""
    from moshi.modules.lora import LoRALinear

    def merge(module: Any) -> None:
        for name, child in module.named_children():
            if isinstance(child, LoRALinear):
                base = child.frozen_W
                delta = child.scaling * (
                    child.lora_B.weight.float() @ child.lora_A.weight.float()
                )
                merged = base.weight.float() + delta.to(base.weight.device)
                linear = torch.nn.Linear(
                    base.in_features,
                    base.out_features,
                    bias=False,
                    device=base.weight.device,
                    dtype=base_dtype,
                )
                with torch.no_grad():
                    linear.weight.copy_(merged.to(base_dtype))
                setattr(module, name, linear)
            else:
                merge(child)

    merge(lm)
    lm.to(dtype=base_dtype)
    for parameter in lm.parameters():
        parameter.requires_grad_(False)
    return lm


def export_merged_checkpoint(
    config: Mapping[str, Any],
    checkpoint: str | Path,
    output: str | Path,
    *,
    loaded: LoadedHibiki | None = None,
    verify: bool = True,
) -> dict[str, Any]:
    from safetensors.torch import load_file

    from .checkpoint import resolve_checkpoint
    from .runtime import resolve_device
    from .trainer import _load_model

    root = resolve_checkpoint(checkpoint)
    output = Path(output).expanduser()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    device = resolve_device(str(config["model"].get("device", "auto")))
    loaded = loaded or _load_model(config, device)
    lm = loaded.lm
    target_device = next(lm.parameters()).device

    adapter_path = root / "adapter.safetensors"
    if not adapter_path.is_file():
        raise FileNotFoundError(f"Checkpoint has no adapter weights: {adapter_path}")
    load_adapter_state_dict(lm, load_file(str(adapter_path), device=str(target_device)))

    lm.eval()
    merge_lora_into_base(lm)
    state = {name: tensor.detach().cpu().contiguous() for name, tensor in lm.state_dict().items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    # Write and verify a temporary file next to the output; only a fully written, verified file
    # is renamed into place, so a crash or a failed check never leaves a model.safetensors that
    # later callers (evaluation.prepare_model_folder skips existing files) would silently reuse.
    # Keep the .safetensors suffix: Moshi's loader picks the load method by suffix.
    partial = output.with_name(f".{output.stem}.partial{output.suffix}")
    partial.unlink(missing_ok=True)
    try:
        report = _write_and_verify(config, lm, state, root, partial, output, target_device, verify)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    os.replace(partial, output)
    output.with_suffix(".export.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def _write_and_verify(
    config: Mapping[str, Any],
    lm: Any,
    state: dict[str, Any],
    root: Path,
    partial: Path,
    output: Path,
    target_device: Any,
    verify: bool,
) -> dict[str, Any]:
    from safetensors.torch import save_file

    save_file(
        state,
        str(partial),
        metadata={
            "format": "hibiki_zero_lm_merged",
            "source_checkpoint": root.name,
            "base_checkpoint_repo": str(config["assets"].get("base_checkpoint_repo")),
            "base_checkpoint_revision": str(config["assets"].get("base_checkpoint_revision")),
        },
    )
    digest = hashlib.sha256()
    with partial.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    report: dict[str, Any] = {
        "output": str(output),
        "sha256": digest.hexdigest(),
        "tensors": len(state),
        "parameters": int(sum(t.numel() for t in state.values())),
        "source_checkpoint": str(root),
        "verified": False,
    }
    if verify:
        report["verification"] = _verify_reload(config, lm, partial, target_device)
        report["verified"] = report["verification"]["passed"]
        if not report["verified"]:
            raise RuntimeError(f"Exported weights do not reproduce the merged model: {report}")
    return report


def _verify_reload(config: Mapping[str, Any], merged_lm: Any, output: Path, device: Any) -> dict[str, Any]:
    """Reload ``output`` with Moshi's loader and compare logits on random tokens."""
    from moshi.models import loaders

    from .trainer import _asset_overrides

    overrides = dict(_asset_overrides(config))
    overrides["moshi_weights"] = str(output)
    info = loaders.CheckpointInfo.from_hf_repo(
        str(config["assets"]["base_checkpoint_repo"]),
        revision=str(config["assets"]["base_checkpoint_revision"]),
        **overrides,
    )
    fresh = info.get_moshi(device=device, dtype=torch.bfloat16)
    _clear_empty_conditioning(fresh)
    fresh.eval()
    generator = torch.Generator(device="cpu").manual_seed(0)
    tokens = torch.randint(0, 2048, (1, 33, 24), generator=generator)
    tokens[:, 0] = torch.randint(4, 1000, (1, 24), generator=generator)
    tokens = tokens.to(device)
    with torch.no_grad():
        expected = merged_lm(tokens)
        actual = fresh(tokens)
    text_diff = (expected.text_logits.float() - actual.text_logits.float()).nan_to_num().abs().max().item()
    audio_diff = (expected.logits.float() - actual.logits.float()).nan_to_num().abs().max().item()
    return {
        "max_abs_text_logit_diff": text_diff,
        "max_abs_audio_logit_diff": audio_diff,
        "passed": text_diff < 1e-2 and audio_diff < 1e-2,
    }
