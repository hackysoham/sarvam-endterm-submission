"""L2 advantages + credit, L3 loss maths, and the RL LoRA policy on a tiny moshi LM (CPU)."""
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rl import advantages  # noqa: E402
from rl.gen import step_time, text_lag  # noqa: E402
from rl.loss import C_FIXED, W_ACOUSTIC, W_SEMANTIC, kl_k3, pg_terms, rl_loss  # noqa: E402

TERMS = ("R1", "R2", "R3", "R4", "R5", "pre")


def fake_reward(vals: dict, guards=0.0):
    t = {k: [] for k in TERMS}
    t.update(vals)
    return dict(terms=t, guards=guards, metrics={})


# ----------------------------------------------------------------------------- L2
def test_group_baseline_batch_std_and_floor():
    g1 = [fake_reward({"R4": [(math.inf, v)]}) for v in (0.2, 0.4, 0.6, 0.8)]
    g2 = [fake_reward({"R4": [(math.inf, v)]}) for v in (0.5, 0.5, 0.5, 0.5)]
    ck, st = advantages.compute([g1, g2], weights=dict(R4=1.0))
    xs = np.array([-0.3, -0.1, 0.1, 0.3, 0, 0, 0, 0])
    sd = xs.std()
    assert st["batch_std"]["R4"] == pytest.approx(sd)
    assert [c[0][1] for c in ck[0]] == pytest.approx(list(np.array([-0.3, -0.1, 0.1, 0.3]) / sd))
    assert all(c[0][1] == 0 for c in ck[1])
    # never the group std: the same g1 alone gives a different scale
    ck_alone, st2 = advantages.compute([g1], weights=dict(R4=1.0))
    assert st2["batch_std"]["R4"] != pytest.approx(sd)
    # floor: a tiny spread is divided by the floor, not blown up
    g3 = [fake_reward({"R4": [(math.inf, 0.5 + 1e-4 * i)]}) for i in range(4)]
    _, st3 = advantages.compute([g3])
    assert st3["batch_std"]["R4"] == advantages.FLOORS["R4"]


def test_missing_values_and_r1_weight_split():
    g = [fake_reward({"R1": [(2.0, None), (4.0, v)]}) for v in (0.0, 1.0)]
    ck, _ = advantages.compute([g], weights=dict(R1=1.0))
    taus = [t for t, _ in ck[0][0]]
    assert 2.0 not in taus and 4.0 in taus
    # weight divided by the clip's 2 checkpoints: z = +-1, c = +-0.5
    assert dict(ck[0][1])[4.0] == pytest.approx(0.5)


def test_guards_raw_on_final():
    g = [fake_reward({"R4": [(math.inf, v)]}, guards=gd) for v, gd in ((0.2, -2.0), (0.8, 0.0))]
    ck, _ = advantages.compute([g], weights=dict(R4=1.0))
    assert dict(ck[0][0])[math.inf] == pytest.approx(-1.0 - 2.0)


def test_credit_assignment_by_sampling_step():
    delays = [0, 0] + [2] * 15 + [0] + [2] * 15
    assert text_lag(delays) == 2
    ckpts = [(1.0, 1.0), (2.0, 10.0), (math.inf, 100.0)]
    steps = np.arange(30)
    ts = np.array([step_time(s, delays) for s in steps])
    A = advantages.credit(ckpts, ts)
    for s, t, a in zip(steps, ts, A):
        exp = 100.0 + (10.0 if t <= 2.0 else 0) + (1.0 if t <= 1.0 else 0)
        assert a == pytest.approx(exp), (s, t)
    # a text token sampled at s is heard at (s + 2) * 0.08 + 0.0248: the "A[t-2]" rule
    assert step_time(0, delays) == pytest.approx(2 * 0.08 + 0.0248)


# ----------------------------------------------------------------------------- L3
def test_clip_and_dual_clip():
    lp_old = torch.zeros(6)
    lp_new = torch.log(torch.tensor([0.5, 1.0, 1.5, 0.5, 1.0, 5.0]))
    adv = torch.tensor([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])
    loss, ratio, clipped = pg_terms(lp_new, lp_old, adv)
    obj = -loss
    assert obj[0] == pytest.approx(0.5) and obj[2] == pytest.approx(1.28)        # clip-higher at 1.28
    assert obj[3] == pytest.approx(-0.8) and obj[5] == pytest.approx(-3.0)       # 1-0.2 floor; dual clip r <= 3
    assert clipped.tolist() == [False, False, True, True, False, True]


def test_kl_k3_zero_and_positive():
    lp = torch.log(torch.tensor([0.2, 0.5]))
    assert kl_k3(lp, lp).abs().max() == 0
    assert (kl_k3(lp, lp + 0.3) > 0).all()


def test_loss_fixed_C_weights_and_ratio_one():
    B, S = 2, 5
    lp_t = torch.zeros(B, S, requires_grad=True)
    lp_a = torch.zeros(B, 16, S, requires_grad=True)
    adv = torch.ones(B, S)
    tm = torch.ones(B, S, dtype=torch.bool)
    am = torch.ones(B, 16, S, dtype=torch.bool)
    loss, st = rl_loss(lp_t, lp_t.detach(), lp_a, lp_a.detach(), lp_a.detach(), adv, tm, am)
    assert st["ratio_t_sum"] == B * S and st["kl_sum"] == 0
    n_aud = B * S * (W_SEMANTIC + 15 * W_ACOUSTIC)
    assert loss.item() == pytest.approx(-(B * S + n_aud) / C_FIXED)
    loss.backward()
    assert lp_t.grad[0, 0].item() == pytest.approx(-1 / C_FIXED)
    assert lp_a.grad[0, 0, 0].item() == pytest.approx(-W_SEMANTIC / C_FIXED)
    assert lp_a.grad[0, 1, 0].item() == pytest.approx(-W_ACOUSTIC / C_FIXED)
    # text-only: audio carries no loss
    lt = torch.zeros(B, S, requires_grad=True)
    la = torch.zeros(B, 16, S, requires_grad=True)
    l2, _ = rl_loss(lt, lt.detach(), la, la.detach(), la.detach(), adv, tm, am, text_only=True)
    assert l2.item() == pytest.approx(-(B * S) / C_FIXED)


# ----------------------------------------------------------------------------- policy on a tiny LM
def test_lora_attach_zero_start_off_switch_and_roundtrip(tmp_path):
    pytest.importorskip("moshi.models.lm")
    from test_parity_tiny import tiny_lm
    from rl import policy
    from rl.logprob import build_delayed_inputs, teacher_forced_logits
    lm = tiny_lm()
    X = torch.randint(0, 40, (2, len(lm.delays), 12))
    X[:, 0] = torch.randint(0, 60, (2, 12))
    Xd, Yd = build_delayed_inputs(X[:, 0], X[:, 1:4], X[:, 4:7], lm.delays, lm.text_initial_token_id, lm.initial_token_id)
    with torch.no_grad():
        ref_t, ref_a = teacher_forced_logits(lm, Xd, Yd)
    names = policy.attach(lm, seed=1)
    assert names and all(n.startswith("transformer.") for n in names)
    assert all(not p.requires_grad for n, p in lm.named_parameters() if "rl_lora_" not in n)
    with torch.no_grad():
        t0, a0 = teacher_forced_logits(lm, Xd, Yd)
        with policy.adapter_off(lm):
            t0_off, a0_off = teacher_forced_logits(lm, Xd, Yd)
    assert torch.equal(t0, t0_off) and torch.equal(a0, a0_off)            # B = 0: exactly the frozen model
    # vs before attach: CPU kernels may differ once base weights stop requiring grad (seen: 2e-6 on Linux)
    assert torch.allclose(t0, ref_t, atol=1e-5) and torch.allclose(a0, ref_a, atol=1e-5)
    for p in policy.lora_parameters(lm):
        if p.shape[1] == 16:                                              # B factors
            torch.nn.init.normal_(p, std=0.5)
    with torch.no_grad():
        t1, _ = teacher_forced_logits(lm, Xd, Yd)
        with policy.adapter_off(lm):
            t_off, _ = teacher_forced_logits(lm, Xd, Yd)
    assert not torch.allclose(t1, ref_t) and torch.equal(t_off, t0_off)
    # gradients reach only the LoRA factors, through checkpointing
    policy.set_checkpointing(lm, True)
    tl, al = teacher_forced_logits(lm, Xd, Yd)
    (tl.float().logsumexp(-1).mean() + al.float().logsumexp(-1).mean()).backward()
    policy.set_checkpointing(lm, False)
    assert all(p.grad is not None for p in policy.lora_parameters(lm))
    # save / load round trip
    import os
    os.environ["RL_ROOT"] = str(tmp_path)
    from rl import safety
    p = safety.prepare_write(tmp_path / "a.safetensors") if hasattr(safety, "prepare_write") else tmp_path / "a.safetensors"
    policy.save(lm, p)
    sd = policy.state_dict(lm)
    for q in policy.lora_parameters(lm):
        q.data.zero_()
    policy.load(lm, p)
    assert all(torch.equal(v, policy.state_dict(lm)[k]) for k, v in sd.items())


def test_ghost_reference_is_exactly_base():
    pytest.importorskip("moshi.models.lm")
    from test_parity_tiny import tiny_lm
    from rl import policy
    from rl.logprob import build_delayed_inputs, teacher_forced_logits
    lm = tiny_lm()
    policy.attach(lm, seed=3)
    for n, p in lm.named_parameters():
        if "rl_lora_B" in n:
            torch.nn.init.normal_(p, std=0.5)
    X = torch.randint(0, 40, (1, len(lm.delays), 10))
    X[:, 0] = torch.randint(0, 60, (1, 10))
    Xd, Yd = build_delayed_inputs(X[:, 0], X[:, 1:4], X[:, 4:7], lm.delays, lm.text_initial_token_id, lm.initial_token_id)
    with torch.no_grad(), policy.adapter_off(lm):
        t_off, a_off = teacher_forced_logits(lm, Xd, Yd)
    with policy.adapter_off(lm, ghost=True):
        t_g, a_g = teacher_forced_logits(lm, Xd, Yd)
    assert t_g.requires_grad                                   # same autograd path as the policy forward
    assert torch.allclose(t_g, t_off, atol=1e-6) and torch.allclose(a_g, a_off, atol=1e-6)
    assert all(not m.rl_ghost and m.rl_lora_on for _, m in policy.lora_modules(lm))
