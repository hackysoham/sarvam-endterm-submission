"""Sampling-consistent log-probs and the teacher-forced forward in sampling-step coordinates.

moshi's sample_token: softmax(logits / T) -> top-k -> renormalised multinomial. So the policy's
probability of a sampled token is softmax over the top-k of logits / T; tokens outside the top-k
have probability 0 (asserted). T == 0 (greedy) is treated as a point mass: log-prob 0 for the argmax.

Teacher forcing works directly in LMGen's delayed coordinates: the transformer input at step s is
rebuilt from the recorded tokens exactly as LMGen's cache serves it (initial tokens while
offset <= delay), so logits at step s are the distribution of the tokens sampled at step s. No
undelay is needed and every action is indexed by its sampling step.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def sampled_logprob(logits: torch.Tensor, tokens: torch.Tensor, temp: float, top_k: int,
                    check_topk: bool = True) -> torch.Tensor:
    """log pi(token) under (temperature, top-k) sampling. logits [..., V], tokens [...]."""
    logits = logits.float()
    if temp is None or temp <= 0:
        return torch.zeros(tokens.shape, dtype=torch.float32, device=logits.device)
    z = logits / float(temp)
    V = z.shape[-1]
    if top_k and 0 < top_k < V:
        kth = torch.topk(z, int(top_k), dim=-1).values[..., -1:]
        z = z.masked_fill(z < kth, float("-inf"))
    lp = F.log_softmax(z, dim=-1)
    out = lp.gather(-1, tokens.long().unsqueeze(-1)).squeeze(-1)
    if check_topk and not torch.isfinite(out).all():
        bad = (~torch.isfinite(out)).nonzero()[:5].tolist()
        raise AssertionError(f"sampled token outside its top-k at positions {bad}")
    return out


def entropy_topk(logits: torch.Tensor, temp: float, top_k: int) -> torch.Tensor:
    z = logits.float() / max(float(temp), 1e-6)
    V = z.shape[-1]
    if top_k and 0 < top_k < V:
        kth = torch.topk(z, int(top_k), dim=-1).values[..., -1:]
        z = z.masked_fill(z < kth, float("-inf"))
    lp = F.log_softmax(z, dim=-1)
    p = lp.exp()
    return -(p * lp.nan_to_num(neginf=0.0)).sum(-1)


def build_delayed_inputs(text: torch.Tensor, audio: torch.Tensor, in_codes: torch.Tensor, delays,
                         text_initial: int, audio_initial: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(X, Y) for lm.forward_text(X) and lm.forward_depformer_training(Y, out).

    text [B, S], audio [B, 16, S] = tokens sampled at step s; in_codes [B, 16, S] = codes fed at s.
    X[:, c, s] = what LMGen's cache serves at offset s:
        generated channels c in 0..16: initial if s <= d_c else token sampled at step s - 1
        input channels c in 17..32:    initial if s <= d_c else code fed at step s - d_c
    Y[:, c, s] for c in 0..16 = token sampled at step s (channels 17.. are unused, set to 0)."""
    B, S = text.shape
    dq = audio.shape[1]
    K = 1 + dq + in_codes.shape[1]
    assert len(delays) == K, (len(delays), K)
    dev = text.device
    X = torch.empty(B, K, S, dtype=torch.long, device=dev)
    gen = torch.cat([text[:, None], audio], dim=1)                          # [B, 17, S]
    steps = torch.arange(S, device=dev)
    for c in range(K):
        d = int(delays[c])
        init = text_initial if c == 0 else audio_initial
        col = torch.full((B, S), init, dtype=torch.long, device=dev)
        if c <= dq:
            src = torch.roll(gen[:, c], 1, dims=1)                         # token sampled at s - 1
        else:
            src = torch.roll(in_codes[:, c - 1 - dq], d, dims=1)           # code fed at s - d
        valid = steps > d
        col[:, valid] = src[:, valid].long()
        X[:, c] = col
    Y = torch.zeros(B, K, S, dtype=torch.long, device=dev)
    Y[:, :1 + dq] = gen.long()
    return X, Y


def action_mask(steps: torch.Tensor, S: int, delays, dq: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """Valid action positions: text [B, S]; audio [B, dq, S] (acoustic tokens sampled at s < d are
    overwritten by initial tokens in LMGen and never reach the output: not actions)."""
    dev = steps.device
    s = torch.arange(S, device=dev)[None]
    text_m = s < steps[:, None]
    d = torch.tensor([int(x) for x in delays[1:1 + dq]], device=dev)
    audio_m = text_m[:, None, :] & (s[:, None, :] >= d[None, :, None])
    return text_m, audio_m


def generation_conditions(lm, model_type: str):
    """(sum_condition, cross_attention_src) for ONE row, exactly as LMGen builds them (None, None when
    the model has no condition fuser, e.g. after the SFT code cleared empty conditioning)."""
    if getattr(lm, "fuser", None) is None:
        return None, None
    from moshi.run_inference import get_condition_tensors
    ct = get_condition_tensors(model_type, lm, batch_size=1, cfg_coef=1)
    cs, cc = lm.fuser.get_sum(ct), lm.fuser.get_cross(ct)
    return (cs.to(lm.dtype) if cs is not None else None), (cc.to(lm.dtype) if cc is not None else None)


def _rows(t, b):
    return None if t is None else t.expand(b, *t.shape[1:])


def teacher_forced_logits(lm, X: torch.Tensor, Y: torch.Tensor, cond=(None, None)):
    """(text_logits [B, S, Vt], audio_logits [B, dq, S, Va]) indexed by sampling step."""
    b = X.shape[0]
    transformer_out, text_logits = lm.forward_text(X, _rows(cond[0], b), _rows(cond[1], b))
    audio_logits = lm.forward_depformer_training(Y, transformer_out)
    return text_logits[:, 0], audio_logits


def sampled_logprob_safe(logits, tokens, temp, top_k):
    """sampled_logprob, but a token that falls just outside the top-k under teacher-forced numerics
    (bf16) gets its untruncated tempered log-prob instead of -inf. -> (log-probs, outside mask)."""
    lp = sampled_logprob(logits, tokens, temp, top_k, check_topk=False)
    bad = ~torch.isfinite(lp)
    if bad.any():
        full = sampled_logprob(logits, tokens, temp, 0, check_topk=False)
        lp = torch.where(bad, full, lp)
    return lp, bad


def teacher_forced_logprobs(lm, text, audio, in_codes, gen_config, autocast=None, cond=(None, None),
                            with_outside=False):
    """Sampling-consistent log-probs [B, S] (text) and [B, 16, S] (audio) of recorded tokens."""
    X, Y = build_delayed_inputs(text, audio, in_codes, lm.delays, lm.text_initial_token_id, lm.initial_token_id)
    ctx = autocast if autocast is not None else torch.autocast(device_type=X.device.type, dtype=torch.bfloat16,
                                                                enabled=X.device.type == "cuda")
    with ctx:
        tl, al = teacher_forced_logits(lm, X, Y, cond)
    lp_t, out_t = sampled_logprob_safe(tl, text, gen_config.get("temp_text", 0.7), gen_config.get("top_k_text", 25))
    lp_a, out_a = sampled_logprob_safe(al, audio, gen_config.get("temp", 0.8), gen_config.get("top_k", 250))
    if with_outside:
        return lp_t, lp_a, tl, al, out_t, out_a
    return lp_t, lp_a, tl, al
