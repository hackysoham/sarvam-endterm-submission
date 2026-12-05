"""export-merged: base model + LoRA adapter -> one plain model.safetensors."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from safetensors.torch import load_file, save_file

from moshi.models.loaders import get_lora_moshi
from moshi.modules.lora import LoRALinear

from sarvam_lora_sft.export import export_merged_checkpoint, merge_lora_into_base
from sarvam_lora_sft.modeling import LoadedHibiki, adapter_state_dict, insert_global_lora


class _ToyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = nn.ModuleList([nn.Linear(8, 8, bias=False) for _ in range(2)])
        self.text_linear = nn.Linear(8, 5, bias=False)
        self.depformer = nn.ModuleList([nn.Linear(8, 8, bias=False)])

    def forward(self, x):
        for layer in self.transformer:
            x = x + layer(x)
        return self.text_linear(x), self.depformer[0](x)


def _trained_toy():
    torch.manual_seed(0)
    lm = _ToyLM().to(torch.bfloat16)
    original = {name: p.detach().clone() for name, p in lm.named_parameters()}
    insert_global_lora(
        lm,
        rank=2,
        scaling=2.0,
        lora_api=SimpleNamespace(get_lora_moshi=get_lora_moshi),
        device="cpu",
        adapter_dtype=torch.float32,
    )
    with torch.no_grad():
        for module in lm.modules():
            if isinstance(module, LoRALinear):
                module.lora_B.weight.normal_()
    return lm, original


def test_merge_is_exactly_base_plus_scaled_lora():
    lm, original = _trained_toy()
    expected = {}
    for name, module in lm.named_modules():
        if isinstance(module, LoRALinear):
            delta = 2.0 * module.lora_B.weight.float() @ module.lora_A.weight.float()
            expected[f"{name}.weight"] = (original[f"{name}.weight"].float() + delta).to(torch.bfloat16)
    merge_lora_into_base(lm)
    assert not any(isinstance(m, LoRALinear) for m in lm.modules())
    state = lm.state_dict()
    assert set(state) == set(original)  # same keys as the plain base model
    for key, value in expected.items():
        torch.testing.assert_close(state[key], value)
    assert all(t.dtype == torch.bfloat16 for t in state.values())


def test_export_writes_one_file_and_leaves_inputs_untouched(tmp_path):
    lm, original = _trained_toy()
    checkpoint = tmp_path / "run" / "checkpoints" / "step_00000100"
    checkpoint.mkdir(parents=True)
    adapter_file = checkpoint / "adapter.safetensors"
    save_file(adapter_state_dict(lm), str(adapter_file))
    adapter_bytes = adapter_file.read_bytes()

    # A fresh base model with zero adapters, as the trainer's loader returns it.
    fresh, _ = _trained_toy()
    with torch.no_grad():
        for module in fresh.modules():
            if isinstance(module, LoRALinear):
                module.lora_B.weight.zero_()
    loaded = LoadedHibiki(checkpoint_info=None, lm=fresh, mimi=None, tokenizer=None)
    config = {
        "model": {"device": "cpu"},
        "assets": {"base_checkpoint_repo": "test/base", "base_checkpoint_revision": "rev"},
    }
    out = tmp_path / "merged" / "model.safetensors"
    report = export_merged_checkpoint(config, checkpoint, out, loaded=loaded, verify=False)

    merged = load_file(str(out))
    assert set(merged) == set(original)
    expected = (
        original["transformer.0.weight"].float()
        + 2.0 * lm.transformer[0].lora_B.weight.float() @ lm.transformer[0].lora_A.weight.float()
    ).to(torch.bfloat16)
    torch.testing.assert_close(merged["transformer.0.weight"], expected)
    assert adapter_file.read_bytes() == adapter_bytes  # adapter file not modified
    assert report["tensors"] == len(original) and report["sha256"]
    assert json.loads(out.with_suffix(".export.json").read_text())["output"] == str(out)
    with pytest.raises(FileExistsError):
        export_merged_checkpoint(config, checkpoint, out, loaded=loaded, verify=False)


def test_failed_export_leaves_no_model_file(tmp_path, monkeypatch):
    """A failed verification must not leave a model.safetensors that callers would reuse."""
    import sarvam_lora_sft.export as export_module

    lm, _ = _trained_toy()
    checkpoint = tmp_path / "run" / "checkpoints" / "step_00000100"
    checkpoint.mkdir(parents=True)
    save_file(adapter_state_dict(lm), str(checkpoint / "adapter.safetensors"))
    fresh, _ = _trained_toy()
    loaded = LoadedHibiki(checkpoint_info=None, lm=fresh, mimi=None, tokenizer=None)
    config = {
        "model": {"device": "cpu"},
        "assets": {"base_checkpoint_repo": "test/base", "base_checkpoint_revision": "rev"},
    }
    seen = {}

    def bad_verify(config, merged_lm, path, device):
        seen["path"] = path
        assert path.name.endswith(".safetensors") and path.exists()
        return {"passed": False}

    monkeypatch.setattr(export_module, "_verify_reload", bad_verify)
    out = tmp_path / "merged" / "model.safetensors"
    with pytest.raises(RuntimeError):
        export_merged_checkpoint(config, checkpoint, out, loaded=loaded, verify=True)
    assert seen["path"] != out
    assert not out.exists() and not seen["path"].exists()
    assert not out.with_suffix(".export.json").exists()
