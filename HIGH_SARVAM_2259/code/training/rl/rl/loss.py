"""Loss (SPEC section 6).

  r_t  = exp(logpi_theta(a_t) - logpi_old(a_t))
  l_t  = -w_t * min(r_t A_t, clip(r_t, 1 - 0.2, 1 + 0.28) A_t); for A_t < 0 also cap r_t at 3 (dual clip)
  L_PG = (1 / C) sum_rollouts sum_t l_t                 C fixed = 32 rollouts x 250 steps (Dr. GRPO)
  L    = L_PG + beta_audio * mean_{audio actions} KL_k3,  KL_k3 = rho - log rho - 1, rho = pi_ref / pi_theta

Token weights (as SFT, text pads 1.0): text 1; semantic audio (codebook 0) 100/115; acoustic 1/115 each.
All tensors are indexed by sampling step: text [B, S], audio [B, 16, S]; A [B, S] is shared by every
token sampled at step s.
"""
from __future__ import annotations

import torch

CLIP_LO, CLIP_HI, DUAL_CLIP = 0.2, 0.28, 3.0
C_FIXED = 32 * 250
W_TEXT, W_SEMANTIC, W_ACOUSTIC = 1.0, 100.0 / 115.0, 1.0 / 115.0


def audio_weights(dq: int, device=None) -> torch.Tensor:
    w = torch.full((dq,), W_ACOUSTIC, device=device)
    w[0] = W_SEMANTIC
    return w


def pg_terms(lp_new: torch.Tensor, lp_old: torch.Tensor, adv: torch.Tensor):
    """Per-token clipped surrogate loss (before weights) and the clip indicator."""
    ratio = torch.exp(lp_new - lp_old)
    s1 = ratio * adv
    s2 = ratio.clamp(1 - CLIP_LO, 1 + CLIP_HI) * adv
    obj = torch.minimum(s1, s2)
    dual = torch.where(adv < 0, torch.maximum(obj, DUAL_CLIP * adv), obj)   # cap r at 3 when A < 0
    clipped = (obj != s1) | ((adv < 0) & (obj < DUAL_CLIP * adv))
    return -dual, ratio, clipped


def kl_k3(lp_theta: torch.Tensor, lp_ref: torch.Tensor) -> torch.Tensor:
    log_rho = lp_ref - lp_theta
    return torch.exp(log_rho) - log_rho - 1.0


def rl_loss(lp_t, lp_t_old, lp_a, lp_a_old, lp_a_ref, adv, text_mask, audio_mask, *,
            beta_audio: float = 0.02, text_only: bool = False, c_fixed: float = C_FIXED,
            n_audio_total: float | None = None):
    """-> (loss for this micro-batch, stats). Masks are bool; adv [B, S].

    For gradient accumulation the PG term is already divided by the fixed C (sum over micro-batches =
    the full update); the KL mean uses n_audio_total (audio actions in the whole update) when given."""
    tm, am = text_mask.float(), audio_mask.float()
    l_t, r_t, c_t = pg_terms(lp_t, lp_t_old, adv)
    pg = (l_t * W_TEXT * tm).sum()
    stats = dict(n_text=tm.sum().item())
    kl_sum = torch.zeros((), device=lp_t.device)
    if not text_only:
        aw = audio_weights(lp_a.shape[1], lp_a.device)[None, :, None]
        l_a, r_a, c_a = pg_terms(lp_a, lp_a_old, adv[:, None, :].expand_as(lp_a))
        pg = pg + (l_a * aw * am).sum()
        kl = kl_k3(lp_a, lp_a_ref)
        kl_sum = (kl * am).sum()
        stats.update(n_audio=am.sum().item(), kl_sum=kl_sum.item(),
                     clip_a=(c_a.float() * am).sum().item(), ratio_a_sum=(r_a * am).sum().item())
    n_a = n_audio_total if n_audio_total else max(1.0, am.sum().item())
    loss = pg / c_fixed + (0.0 if text_only else beta_audio) * kl_sum / n_a
    stats.update(pg=(pg / c_fixed).item(), clip_t=(c_t.float() * tm).sum().item(),
                 ratio_t_sum=(r_t * tm).sum().item())
    return loss, stats
