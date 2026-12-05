"""Atomic, adapter-only checkpoints and resumable trainer state."""

from __future__ import annotations

import json
import os
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import save_file


class CheckpointError(RuntimeError):
    """Raised when a checkpoint cannot be written or resumed safely."""


def capture_rng_state() -> dict[str, Any]:
    """Capture CPU/CUDA/Python/NumPy RNG state for reproducible continuation."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore RNGs captured by :func:`capture_rng_state`."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state["torch_cuda"]])


def adapter_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Extract only native Moshi LoRA A/B matrices into independent CPU tensors."""
    result: dict[str, torch.Tensor] = {}
    for name, value in model.state_dict().items():
        if name.endswith(".lora_A.weight") or name.endswith(".lora_B.weight"):
            result[name] = value.detach().to(device="cpu").contiguous().clone()
    if not result:
        raise CheckpointError("No Moshi LoRA A/B weights found; refusing empty adapter save")
    return result


def save_checkpoint(
    *,
    output_dir: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    resolved_config: dict[str, Any],
    trainer_state: dict[str, Any],
    metadata: dict[str, Any],
) -> Path:
    """Write one immutable checkpoint directory; never overwrite an existing step."""
    root = Path(output_dir)
    checkpoints = root / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    step = int(trainer_state["global_step"])
    final_dir = checkpoints / f"step_{step:08d}"
    if final_dir.exists():
        raise CheckpointError(f"Refusing to overwrite existing checkpoint: {final_dir}")

    temp_dir = Path(tempfile.mkdtemp(prefix=f".step_{step:08d}_", dir=checkpoints))
    try:
        save_file(adapter_state_dict(model), str(temp_dir / "adapter.safetensors"))
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "rng": capture_rng_state(),
            },
            temp_dir / "training_state.pt",
        )
        (temp_dir / "resolved_config.json").write_text(
            json.dumps(resolved_config, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        combined_metadata = dict(metadata)
        combined_metadata.update(trainer_state)
        (temp_dir / "metadata.json").write_text(
            json.dumps(combined_metadata, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        # Rename on the same volume so incomplete writes never appear as valid checkpoints.
        os.replace(temp_dir, final_dir)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    latest_temp = checkpoints / ".latest.tmp"
    latest_temp.write_text(final_dir.name + "\n", encoding="utf-8")
    os.replace(latest_temp, checkpoints / "latest.txt")
    return final_dir


def resolve_checkpoint(path: str | Path) -> Path:
    """Resolve either a checkpoint directory or a checkpoints/latest pointer."""
    candidate = Path(path).expanduser()
    if candidate.is_dir():
        return candidate.resolve()
    if candidate.is_file() and candidate.name == "latest.txt":
        step_name = candidate.read_text(encoding="utf-8").strip()
        resolved = candidate.parent / step_name
        if not resolved.is_dir():
            raise CheckpointError(f"Latest pointer references missing checkpoint: {resolved}")
        return resolved.resolve()
    if candidate.name == "latest":
        pointer = candidate.parent / "latest.txt"
        if pointer.is_file():
            return resolve_checkpoint(pointer)
    raise CheckpointError(f"Checkpoint path is not a valid directory or latest pointer: {candidate}")


def load_training_state(
    checkpoint_dir: str | Path,
    *,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Restore optimizer/scheduler/RNG state and return trainer metadata."""
    root = resolve_checkpoint(checkpoint_dir)
    state_path = root / "training_state.pt"
    metadata_path = root / "metadata.json"
    if not state_path.is_file() or not metadata_path.is_file():
        raise CheckpointError(f"Incomplete resume checkpoint: {root}")

    state = torch.load(state_path, map_location=map_location, weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None:
        if state.get("scheduler") is None:
            raise CheckpointError("Checkpoint has no scheduler state but a scheduler was configured")
        scheduler.load_state_dict(state["scheduler"])
    restore_rng_state(state["rng"])
    return json.loads(metadata_path.read_text(encoding="utf-8"))
