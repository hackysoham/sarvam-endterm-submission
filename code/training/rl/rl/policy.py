"""The RL LoRA (SPEC section 2): rank 16, alpha 32 (scaling 2), dropout 0, on every nn.Linear inside the
temporal transformer (lm.transformer: attention in/out projections, gating in/out). Depth transformer,
embeddings, heads and Mimi stay frozen.

The existing nn.Linear objects are turned into RLLoRALinear in place (class swap + two new parameters),
so the 6 GB of base weights are not copied, isinstance(m, nn.Linear) still holds (moshi asserts it) and
`.weight` is the untouched base weight. LoRA factors are fp32 master weights, cast to the activation dtype
in forward. B starts at zero, so the policy starts exactly at v9_best.

Reference policy = same module with the adapter switched off (adapter_off()); no second model copy.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

RANK, ALPHA = 16, 32


def _lora_forward(self, x):
    out = F.linear(x, self.weight, self.bias)
    if self.rl_lora_on and self.rl_scale:
        a = self.rl_lora_A.to(x.dtype)
        b = self.rl_lora_B.to(x.dtype)
        out = out + F.linear(F.linear(x, a), b) * (0.0 if self.rl_ghost else self.rl_scale)
    return out


class RLLoRALinear(nn.Linear):
    """Attention projections: stays an nn.Linear (moshi checks isinstance for device / dtype)."""
    rl_lora_on: bool = True
    rl_ghost: bool = False
    rl_scale: float = ALPHA / RANK
    forward = _lora_forward


class RLLoRAGating(nn.Module):
    """Gating linear_in / linear_out: must NOT be an nn.Linear, otherwise moshi's gating takes its fused
    kernel path, which reads .weight directly and would silently skip the adapter."""
    rl_lora_on: bool = True
    rl_ghost: bool = False
    rl_scale: float = ALPHA / RANK
    forward = _lora_forward


LORA_CLASSES = (RLLoRALinear, RLLoRAGating)


def _cross_attention_linears(root: nn.Module) -> set[int]:
    ids = set()
    for m in root.modules():
        if getattr(m, "cross_attention", False):
            ids |= {id(x) for x in m.modules() if isinstance(x, nn.Linear)}
    return ids


def attach(lm, rank: int = RANK, alpha: float = ALPHA, seed: int = 0) -> list[str]:
    """Add the RL LoRA to lm.transformer in place; returns the wrapped module names."""
    root = lm.transformer
    skip = _cross_attention_linears(root)
    g = torch.Generator(device="cpu").manual_seed(seed)
    names = []
    for name, m in root.named_modules():
        if type(m) is not nn.Linear or id(m) in skip:
            continue
        dev = m.weight.device
        a = torch.empty(rank, m.in_features, dtype=torch.float32)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=g)
        m.__class__ = RLLoRAGating if ".gating" in "." + name else RLLoRALinear
        m.rl_lora_A = nn.Parameter(a.to(dev))
        m.rl_lora_B = nn.Parameter(torch.zeros(m.out_features, rank, dtype=torch.float32, device=dev))
        m.rl_scale = alpha / rank
        m.rl_lora_on = True
        names.append("transformer." + name)
    if not names:
        raise RuntimeError("no nn.Linear found in lm.transformer: moshi layout changed?")
    for n, p in lm.named_parameters():
        p.requires_grad_("rl_lora_" in n)
    return names


def lora_modules(lm):
    return [(n, m) for n, m in lm.named_modules() if isinstance(m, LORA_CLASSES)]


def lora_parameters(lm):
    return [p for n, p in lm.named_parameters() if "rl_lora_" in n]


@contextmanager
def adapter_off(lm, ghost: bool = False):
    """Reference policy. ghost=True computes the adapter path and multiplies it by 0.0: the output is
    exactly the base model's, but the graph still requires grad, so torch.compile / autograd pick the same
    kernels as the policy's own forward (otherwise bf16 kernel differences show up as KL noise)."""
    mods = [m for _, m in lora_modules(lm)]
    prev = [(m.rl_lora_on, m.rl_ghost) for m in mods]
    for m in mods:
        if ghost:
            m.rl_ghost = True
        else:
            m.rl_lora_on = False
    try:
        yield
    finally:
        for m, (on, gh) in zip(mods, prev):
            m.rl_lora_on, m.rl_ghost = on, gh


def set_scale(lm, factor: float) -> None:
    """Selection (SPEC 11): scale the RL LoRA by s (multiplies alpha / rank)."""
    for _, m in lora_modules(lm):
        m.rl_scale = factor * ALPHA / RANK


def state_dict(lm) -> dict[str, torch.Tensor]:
    return {f"{n}.{k}": getattr(m, k).detach().float().cpu().contiguous()
            for n, m in lora_modules(lm) for k in ("rl_lora_A", "rl_lora_B")}


def save(lm, path, meta: dict | None = None) -> Path:
    from safetensors.torch import save_file
    from .safety import prepare_write
    p = prepare_write(path)
    tmp = p.with_suffix(".tmp")
    md = {k: str(v) for k, v in (meta or {}).items()}
    md.update(rank=str(RANK), alpha=str(ALPHA))
    save_file(state_dict(lm), str(tmp), metadata=md)
    tmp.replace(p)
    return p


def load(lm, path) -> None:
    from safetensors.torch import load_file
    sd = load_file(str(path))
    mods = dict(lora_modules(lm))
    seen = 0
    for key, t in sd.items():
        name, attr = key.rsplit(".", 1)
        getattr(mods[name], attr).data.copy_(t.to(getattr(mods[name], attr).device))
        seen += 1
    if seen != 2 * len(mods):
        raise RuntimeError(f"adapter {path}: {seen} tensors for {len(mods)} modules")


@torch.no_grad()
def merged_delta(m) -> torch.Tensor:
    return (m.rl_lora_B @ m.rl_lora_A) * m.rl_scale


def set_checkpointing(lm, on: bool) -> None:
    for mod in (lm.transformer, getattr(lm, "depformer", None)):
        if mod is not None and hasattr(mod, "checkpointing"):
            mod.checkpointing = on
