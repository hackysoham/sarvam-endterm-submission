from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class TokenSpan:
    """Merged CTC token span with half-open frame indices ``[start, end)``."""

    token: int
    start: int
    end: int
    score: float


def ctc_forced_align(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: torch.Tensor | None = None,
    target_lengths: torch.Tensor | None = None,
    blank: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch CTC Viterbi forced alignment matching ``torchaudio.functional.forced_align``.

    Args:
        log_probs: Log-probabilities of shape ``(1, T, C)``.
        targets: Target token IDs of shape ``(1, L)``.
        input_lengths: Optional tensor of shape ``(1,)`` giving valid frame count ``T``.
        target_lengths: Optional tensor of shape ``(1,)`` giving target length ``L``.
        blank: CTC blank token ID.

    Returns:
        Tuple ``(aligned_tokens, scores)`` each of shape ``(1, T)`` where ``scores``
        contains the per-frame log-probability of the aligned token.
    """
    if log_probs.ndim != 3 or log_probs.shape[0] != 1:
        raise RuntimeError(
            f"The batch dimension for log_probs must be 1, got shape {tuple(log_probs.shape)}"
        )
    if targets.ndim != 2 or targets.shape[0] != 1:
        raise RuntimeError(
            f"The batch dimension for targets must be 1, got shape {tuple(targets.shape)}"
        )

    T = int(input_lengths[0].item()) if input_lengths is not None else log_probs.shape[1]
    L = int(target_lengths[0].item()) if target_lengths is not None else targets.shape[1]

    if T <= 0:
        raise RuntimeError("input_lengths must be positive for CTC forced alignment")
    if L == 0:
        path = torch.full((1, T), blank, dtype=torch.int64, device=log_probs.device)
        scores = log_probs[0, :T, blank].unsqueeze(0)
        return path, scores

    labels = targets[0, :L].tolist()
    # Minimum frames needed: L tokens + number of adjacent identical token pairs
    min_frames = L + sum(1 for i in range(1, L) if labels[i] == labels[i - 1])
    if T < min_frames:
        raise RuntimeError(
            f"targets length ({L}, min_frames={min_frames}) is too long for CTC input length ({T})"
        )

    lp = log_probs[0, :T].detach().cpu().to(torch.float64)
    S = 2 * L + 1
    neg_inf = float("-inf")

    dp = torch.full((T, S), neg_inf, dtype=torch.float64)
    bp = torch.full((T, S), -1, dtype=torch.int64)
    sym = [blank if s % 2 == 0 else int(labels[s // 2]) for s in range(S)]
    sym_t = torch.tensor(sym, dtype=torch.int64)

    dp[0, 0] = lp[0, blank]
    dp[0, 1] = lp[0, labels[0]]

    for t in range(1, T):
        frame_lp = lp[t, sym_t]
        prev = dp[t - 1]

        # Candidate 0: stay at state s
        best = prev.clone()
        arg = torch.arange(S, dtype=torch.int64)

        # Candidate 1: advance from s - 1
        adv = torch.full((S,), neg_inf, dtype=torch.float64)
        adv[1:] = prev[:-1]
        mask1 = adv > best
        best = torch.where(mask1, adv, best)
        arg = torch.where(mask1, torch.arange(S, dtype=torch.int64) - 1, arg)

        # Candidate 2: skip blank from s - 2 when s is odd (label state) and labels differ
        # Note: in 2L+1 layout, label states are at odd indices (1, 3, 5, ...).
        # Skipping from label state (s-2) to label state s is allowed iff labels[(s)//2] != labels[(s-2)//2].
        skip = torch.full((S,), neg_inf, dtype=torch.float64)
        for s in range(3, S, 2):
            if labels[s // 2] != labels[s // 2 - 1]:
                skip[s] = prev[s - 2]
        mask2 = skip > best
        best = torch.where(mask2, skip, best)
        arg = torch.where(mask2, torch.arange(S, dtype=torch.int64) - 2, arg)

        dp[t] = best + frame_lp
        bp[t] = arg

    # Terminal state: either final label (S-1? No: S-1 is final blank, S-2 is final label)
    s_end = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    if not torch.isfinite(dp[T - 1, s_end]):
        raise RuntimeError("CTC forced alignment failed: no valid alignment path found")

    path_tokens = [0] * T
    path_scores = [0.0] * T
    s = int(s_end)
    for t in range(T - 1, -1, -1):
        tok = sym[s]
        path_tokens[t] = tok
        path_scores[t] = float(lp[t, tok].item())
        s = int(bp[t, s].item())

    aligned_t = torch.tensor([path_tokens], dtype=torch.int64, device=log_probs.device)
    scores_t = torch.tensor([path_scores], dtype=log_probs.dtype, device=log_probs.device)
    return aligned_t, scores_t


def merge_tokens(
    aligned_tokens: torch.Tensor,
    scores: torch.Tensor,
    blank: int = 0,
) -> list[TokenSpan]:
    """Merge consecutive identical non-blank tokens into half-open ``TokenSpan``s.

    Matches ``torchaudio.functional.merge_tokens`` semantics:
    consecutive identical non-blank frames merge into one span; blank frames
    separate spans (including repeated target labels).
    """
    toks = aligned_tokens.tolist()
    scs = scores.tolist()
    spans: list[TokenSpan] = []

    i = 0
    n = len(toks)
    while i < n:
        tok = int(toks[i])
        if tok == blank:
            i += 1
            continue
        j = i + 1
        score_sum = float(scs[i])
        while j < n and int(toks[j]) == tok:
            score_sum += float(scs[j])
            j += 1
        spans.append(TokenSpan(token=tok, start=i, end=j, score=score_sum / (j - i)))
        i = j

    return spans
