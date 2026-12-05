"""v8 content-only KL to the base model (losses.content_kl_divergence + trainer wiring)."""
from dataclasses import dataclass
import math

import pytest
import torch
from torch import nn

from sarvam_lora_sft.losses import compute_training_loss, content_kl_divergence
from sarvam_lora_sft.trainer import _content_kl_settings, lora_disabled


@dataclass
class Out:
    logits: torch.Tensor
    mask: torch.Tensor
    text_logits: torch.Tensor
    text_mask: torch.Tensor


def _out(text, time=4, audio_vocab=5):
    return Out(torch.zeros(1, 16, time, audio_vocab, requires_grad=True),
               torch.ones(1, 16, time, dtype=torch.bool),
               text.clone().requires_grad_(True), torch.ones(1, 1, time, dtype=torch.bool))


def _tokens(text_targets):
    t = torch.zeros(1, 33, len(text_targets), dtype=torch.long)
    t[0, 0] = torch.tensor(text_targets)
    return t


def test_identical_distributions_give_zero_kl():
    logits = torch.randn(1, 1, 4, 8)
    kl, n = content_kl_divergence(logits[:, 0], logits[:, 0], torch.tensor([[5, 3, 6, 0]]),
                                  torch.ones(1, 4, dtype=torch.bool))
    assert n == 2 and kl.item() == pytest.approx(0.0, abs=1e-6)


def test_only_word_frames_count_and_pad_columns_are_ignored():
    student = torch.zeros(1, 4, 8)
    reference = torch.zeros(1, 4, 8)
    # Differences ONLY at PAD/EPAD target frames, or ONLY in the PAD/EPAD columns,
    # must not create any KL: the term never touches timing.
    reference[0, 1, 5] = 9.0          # frame 1 has target PAD
    reference[0, 0, 3] = 9.0          # PAD column at a word frame
    reference[0, 2, 0] = 9.0          # EPAD column at a word frame
    targets = torch.tensor([[5, 3, 6, 0]])
    kl, n = content_kl_divergence(student, reference, targets, torch.ones(1, 4, dtype=torch.bool))
    assert n == 2 and kl.item() == pytest.approx(0.0, abs=1e-6)


def test_kl_matches_hand_computation_and_respects_valid_mask():
    student = torch.tensor([[[0.0, 0.0, 0.0, 0.0, 1.0, 0.0]]])      # [1, 1 frame, V=6]
    reference = torch.tensor([[[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]])
    targets = torch.tensor([[4]])
    kl, _ = content_kl_divergence(student, reference, targets, torch.ones(1, 1, dtype=torch.bool))
    keep = [1, 2, 4, 5]                                              # 0 and 3 removed
    p = torch.softmax(reference[0, 0, keep], -1)
    q = torch.softmax(student[0, 0, keep], -1)
    assert kl.item() == pytest.approx(float((p * (p / q).log()).sum()), rel=1e-5)
    none, n = content_kl_divergence(student, reference, targets, torch.zeros(1, 1, dtype=torch.bool))
    assert none is None and n == 0


def test_compute_training_loss_adds_weighted_kl_and_keeps_native_total():
    targets = [5, 3, 6, 0]
    ref = torch.randn(1, 1, 4, 8)
    student = torch.randn(1, 1, 4, 8)
    base = compute_training_loss(_out(student), _tokens(targets), pad_token_id=(3, 0))
    with_kl = compute_training_loss(_out(student), _tokens(targets), pad_token_id=(3, 0),
                                    reference_text_logits=ref, content_kl_weight=0.5)
    assert with_kl.content_kl is not None and with_kl.content_kl_count == 2
    assert with_kl.total.item() == pytest.approx(base.total.item() + 0.5 * with_kl.content_kl.item(), rel=1e-5)
    assert with_kl.native_total.item() == pytest.approx(base.total.item(), rel=1e-5)  # CE only
    with_kl.total.backward()                                         # gradient flows to the student


def test_kl_weight_without_reference_is_an_error_and_logging_only_is_allowed():
    targets = [5, 3, 6, 0]
    with pytest.raises(ValueError):
        compute_training_loss(_out(torch.randn(1, 1, 4, 8)), _tokens(targets), content_kl_weight=0.1)
    r = compute_training_loss(_out(torch.randn(1, 1, 4, 8)), _tokens(targets), pad_token_id=(3, 0),
                              reference_text_logits=torch.randn(1, 1, 4, 8), content_kl_weight=0.0)
    assert r.content_kl is not None and r.total.item() == pytest.approx(r.native_total.item(), rel=1e-6)


def test_content_kl_settings_from_config():
    assert _content_kl_settings({}) == (0.0, 1.0)
    assert _content_kl_settings({"content_kl": {"enabled": False, "weight": 3}}) == (0.0, 1.0)
    assert _content_kl_settings({"content_kl": {"enabled": True, "weight": 0.2, "temperature": 2}}) == (0.2, 2.0)
    with pytest.raises(ValueError):
        _content_kl_settings({"content_kl": {"enabled": True, "weight": -1}})


class FakeLoRA(nn.Module):
    """Same forward as moshi.modules.lora.LoRALinear."""

    def __init__(self):
        super().__init__()
        self.frozen_W = nn.Linear(3, 3, bias=False)
        self.lora_A = nn.Linear(3, 2, bias=False)
        self.lora_B = nn.Linear(2, 3, bias=False)
        self.scaling = 2.0

    def forward(self, x):
        return self.frozen_W(x) + self.lora_B(self.lora_A(x)) * self.scaling


def test_lora_disabled_gives_exact_base_output_and_restores_scaling():
    torch.manual_seed(0)
    model = nn.Sequential(FakeLoRA(), FakeLoRA())
    x = torch.randn(4, 3)
    base = model[1].frozen_W(model[0].frozen_W(x))
    with_lora = model(x)
    with lora_disabled(model):
        assert torch.allclose(model(x), base)
    assert all(m.scaling == 2.0 for m in model)
    assert torch.allclose(model(x), with_lora)
    try:
        with lora_disabled(model):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert all(m.scaling == 2.0 for m in model)
    with pytest.raises(RuntimeError):
        with lora_disabled(nn.Linear(2, 2)):
            pass


def test_reference_pass_does_not_cut_lora_gradients_under_autocast():
    """Regression: the no-grad base pass shared the training autocast block, whose cached
    bf16 casts of the fp32 LoRA weights had no grad_fn (v8 crash: 'does not require grad')."""
    import torch
    from torch import nn
    from types import SimpleNamespace

    from sarvam_lora_sft.trainer import _autocast_context, _reference_text_logits

    class _Lora(nn.Module):
        def __init__(self):
            super().__init__()
            self.frozen_W = nn.Linear(4, 4, bias=False).bfloat16().requires_grad_(False)
            self.lora_A = nn.Linear(4, 2, bias=False)
            self.lora_B = nn.Linear(2, 4, bias=False)
            nn.init.normal_(self.lora_B.weight)
            self.scaling = 1.0

        def forward(self, x):
            return self.frozen_W(x) + self.lora_B(self.lora_A(x)) * self.scaling

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = _Lora()

        def forward(self, x):
            return SimpleNamespace(text_logits=self.layer(x))

    model, x, device = _Model(), torch.randn(3, 4), torch.device("cpu")
    reference = _reference_text_logits(model, x, device=device, precision="bf16")
    assert not reference.requires_grad and model.layer.scaling == 1.0
    with _autocast_context(device, "bf16"):
        out = model(x).text_logits
    assert out.requires_grad
    out.float().sum().backward()
    assert model.layer.lora_A.weight.grad is not None
