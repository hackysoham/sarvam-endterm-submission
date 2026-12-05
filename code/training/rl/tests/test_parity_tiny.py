"""L-test (CPU, fp32): LMGen sampling vs teacher-forced log-probs on a tiny random moshi LMModel with
Hibiki's delay pattern (text 0, semantic 0, acoustic 2; input semantic 0, input acoustic 2).

This is the local stand-in for P2: it checks build_delayed_inputs / action_mask / sampled_logprob
against moshi's own streaming generator, including the initial-token handling and top-k."""
import pytest

torch = pytest.importorskip("torch")
moshi_lm = pytest.importorskip("moshi.models.lm")

from rl.logprob import action_mask, build_delayed_inputs, sampled_logprob, teacher_forced_logits  # noqa: E402


def tiny_lm(dq=3):
    torch.manual_seed(0)
    delays = [0] + [0] + [2] * (dq - 1) + [0] + [2] * (dq - 1)
    lm = moshi_lm.LMModel(
        delays=delays, n_q=2 * dq, dep_q=dq, card=40, text_card=60, dim=32, num_heads=2, num_layers=2,
        hidden_scale=2, depformer_dim=16, depformer_num_heads=2, depformer_num_layers=1,
        depformer_multi_linear=True, depformer_weights_per_step=True, depformer_pos_emb="none",
        norm="rms_norm_f32", positional_embedding="rope", context=100, gating="silu",
        existing_text_padding_id=3, device="cpu", dtype=torch.float32)
    # make the logits peaky enough that top-k matters but sampling still varies
    with torch.no_grad():
        for p in lm.parameters():
            p.mul_(1.5)
    return lm.eval()


def run_gen(lm, B, S, temp, temp_text, top_k, top_k_text, seed, dq):
    rec = dict(text=[], audio=[], tl=[], al=[])
    orig = lm.forward_depformer

    def wrapped(cb, seq, out):
        lg = orig(cb, seq, out)
        rec["al"].append(lg[:, 0, 0].clone())
        return lg
    lm.forward_depformer = wrapped
    gen = moshi_lm.LMGen(lm, temp=temp, temp_text=temp_text, top_k=top_k, top_k_text=top_k_text,
                         on_text_hook=lambda t: rec["text"].append(t.clone()),
                         on_audio_hook=lambda a: rec["audio"].append(a.clone()),
                         on_text_logits_hook=lambda l: rec["tl"].append(l[:, 0, 0].clone()))
    g = torch.Generator().manual_seed(seed)
    in_codes = torch.randint(0, 40, (B, dq, S), generator=g)
    torch.manual_seed(seed)
    with gen.streaming(B):
        for s in range(S):
            gen.step(in_codes[:, :, s:s + 1])
    lm.forward_depformer = orig
    text = torch.stack(rec["text"], 1)
    audio = torch.stack(rec["audio"], 2)
    tl = torch.stack(rec["tl"], 1)
    al = torch.stack(rec["al"], 1).view(B, S, dq, -1).permute(0, 2, 1, 3)
    return text, audio, in_codes, tl, al


@pytest.mark.parametrize("temps", [(0.6, 0.7, 10, 8), (1.0, 1.0, 0, 0)])
def test_teacher_forced_matches_generator(temps):
    dq, B, S = 3, 3, 24
    lm = tiny_lm(dq)
    temp, temp_text, top_k, top_k_text = temps
    text, audio, in_codes, tl_gen, al_gen = run_gen(lm, B, S, temp, temp_text, top_k, top_k_text, 7, dq)
    X, Y = build_delayed_inputs(text, audio, in_codes, lm.delays, lm.text_initial_token_id, lm.initial_token_id)
    with torch.no_grad():
        tl, al = teacher_forced_logits(lm, X, Y)
    tmask, amask = action_mask(torch.full((B,), S), S, lm.delays, dq)
    # logits equal at every valid action position
    assert torch.allclose(tl, tl_gen, atol=5e-3, rtol=1e-4), (tl - tl_gen).abs().max()
    diff_a = (al - al_gen).abs().amax(-1)
    assert diff_a[amask].max() < 1e-4 * al.abs().max() + 2e-3, diff_a[amask].max()
    # acoustic tokens at s < 2 are not actions (LMGen overwrites them with initial tokens)
    assert not amask[:, 1:, :2].any() and amask[:, 0, :].all()
    lp_gen = sampled_logprob(tl_gen, text, temp_text, top_k_text)
    lp_tf = sampled_logprob(tl, text, temp_text, top_k_text)
    assert torch.allclose(lp_gen, lp_tf, atol=2e-3)
    lpa_gen = sampled_logprob(al_gen, audio, temp, top_k, check_topk=False)
    lpa_tf = sampled_logprob(al, audio, temp, top_k, check_topk=False)
    assert torch.isfinite(lpa_tf[amask]).all(), "sampled audio token outside top-k at a valid position"
    assert (lpa_gen - lpa_tf)[amask].abs().max() < 2e-3


def test_greedy_argmax_agreement():
    dq, B, S = 3, 2, 20
    lm = tiny_lm(dq)
    text, audio, in_codes, _, _ = run_gen(lm, B, S, 0.0, 0.0, 0, 0, 3, dq)
    X, Y = build_delayed_inputs(text, audio, in_codes, lm.delays, lm.text_initial_token_id, lm.initial_token_id)
    with torch.no_grad():
        tl, al = teacher_forced_logits(lm, X, Y)
    _, amask = action_mask(torch.full((B,), S), S, lm.delays, dq)
    assert (tl.argmax(-1) == text).all()
    assert (al.argmax(-1) == audio)[amask].all()
