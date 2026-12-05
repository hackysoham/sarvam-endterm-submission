import json

import pytest
import torch
from torch import nn

from sarvam_lora_sft.checkpoint import (
    CheckpointError,
    load_training_state,
    resolve_checkpoint,
    save_checkpoint,
)


class _AdapterLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = nn.Linear(3, 2, bias=False)
        self.lora_B = nn.Linear(2, 4, bias=False)
        self.frozen_W = nn.Linear(3, 4, bias=False)


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = _AdapterLayer()
        self.layer.frozen_W.weight.requires_grad_(False)


def _make_optimizer(model):
    return torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3
    )


def test_adapter_only_checkpoint_and_latest_pointer_round_trip(tmp_path):
    model = _TinyModel()
    optimizer = _make_optimizer(model)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    output = save_checkpoint(
        output_dir=tmp_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        resolved_config={"seed": 42},
        trainer_state={"global_step": 3, "epoch": 0, "batch_cursor": 3},
        metadata={"base_revision": "test-revision"},
    )

    assert (output / "adapter.safetensors").is_file()
    assert (output / "training_state.pt").is_file()
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["global_step"] == 3
    latest = resolve_checkpoint(tmp_path / "checkpoints" / "latest")
    assert latest == output.resolve()

    resumed_model = _TinyModel()
    resumed_optimizer = _make_optimizer(resumed_model)
    resumed_scheduler = torch.optim.lr_scheduler.LambdaLR(
        resumed_optimizer, lambda _: 1.0
    )
    state = load_training_state(
        output, optimizer=resumed_optimizer, scheduler=resumed_scheduler
    )
    assert state["global_step"] == 3
    assert resumed_optimizer.state_dict()["param_groups"][0]["lr"] == pytest.approx(
        optimizer.state_dict()["param_groups"][0]["lr"]
    )


def test_checkpoint_refuses_to_overwrite_same_step(tmp_path):
    model = _TinyModel()
    optimizer = _make_optimizer(model)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    kwargs = dict(
        output_dir=tmp_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        resolved_config={},
        trainer_state={"global_step": 1},
        metadata={},
    )
    save_checkpoint(**kwargs)
    with pytest.raises(CheckpointError, match="Refusing to overwrite"):
        save_checkpoint(**kwargs)


def test_adapter_only_checkpoint_requires_lora_keys(tmp_path):
    model = nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    with pytest.raises(CheckpointError, match="No Moshi LoRA"):
        save_checkpoint(
            output_dir=tmp_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            resolved_config={},
            trainer_state={"global_step": 1},
            metadata={},
        )
