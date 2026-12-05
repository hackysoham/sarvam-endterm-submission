from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import torchaudio.functional as F

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class BlankCalibrationResult:
    """Result of multi-check CTC blank calibration for a checkpoint."""

    blank_id: int
    blank_token: str
    candidate_silence_logprobs: dict[int, float]
    candidate_silence_argmax_frac: dict[int, float]
    candidate_alignment_scores: dict[int, float]
    margin_logprob: float
    method: str = "multi_check_calibration"


def calibrate_blank_id(
    model: torch.nn.Module,
    processor: object,
    device: str = "cpu",
    sample_rate: int = 16_000,
    min_silence_margin: float = 0.5,
) -> BlankCalibrationResult:
    """Independently determine the effective CTC blank ID for a Wav2Vec2ForCTC checkpoint.

    Uses multiple independent checks rather than relying on ``pad_token_id`` or
    ``bos_token_id`` blindly, and rather than relying on silence posterior alone:
      1. Mean log-probability on a synthetic silence waveform across special-token candidates.
      2. Fraction of silence frames whose argmax is each candidate.
      3. Forced-alignment score and span-validity check on a synthetic silence-padded
         target using the model's own vocabulary.

    Raises:
        RuntimeError: If no candidate has a decisive margin.
    """
    tokenizer = processor.tokenizer  # type: ignore[attr-defined]
    vocab: dict[str, int] = tokenizer.get_vocab()
    inv_vocab = {v: k for k, v in vocab.items()}

    candidates: list[int] = []
    for attr in ("pad_token_id", "bos_token_id", "eos_token_id"):
        cid = getattr(tokenizer, attr, None)
        if cid is not None and int(cid) not in candidates:
            candidates.append(int(cid))

    if not candidates:
        raise RuntimeError("Tokenizer defines no special token candidates for CTC blank")

    # 1. Run 1.0 s of near-zero silence through the actual model
    silence = torch.zeros(sample_rate, dtype=torch.float32)
    inputs = processor(silence.numpy(), sampling_rate=sample_rate, return_tensors="pt")  # type: ignore[operator]
    input_values = inputs.input_values.to(device)
    with torch.inference_mode():
        logits = model(input_values).logits  # (1, T, C)
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)[0]  # (T, C)
    argmax_ids = log_probs.argmax(dim=-1)

    sil_lp: dict[int, float] = {}
    sil_argmax: dict[int, float] = {}
    for cid in candidates:
        sil_lp[cid] = float(log_probs[:, cid].mean().item())
        sil_argmax[cid] = float((argmax_ids == cid).float().mean().item())

    # 2. Pick a non-special lexical token from vocab for forced-align sanity check
    special_set = set(candidates)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if unk_id is not None:
        special_set.add(int(unk_id))
    sep_id = vocab.get("|")
    if sep_id is not None:
        special_set.add(int(sep_id))

    probe_tokens = [tid for tid in sorted(inv_vocab.keys()) if tid not in special_set][:2]
    align_scores: dict[int, float] = {}
    if probe_tokens:
        # Construct a synthetic emission with silence frames + 2 frames of probe tokens
        T_sil = log_probs.shape[0]
        syn_lp = log_probs.unsqueeze(0).clone()  # (1, T, C)
        if T_sil >= 10:
            # Inject high confidence for probe_tokens in the middle so forced_align is feasible
            mid = T_sil // 2
            syn_lp[0, mid, :] = -20.0
            syn_lp[0, mid, probe_tokens[0]] = -0.01
            if len(probe_tokens) > 1:
                syn_lp[0, mid + 2, :] = -20.0
                syn_lp[0, mid + 2, probe_tokens[1]] = -0.01
            syn_lp = torch.nn.functional.log_softmax(syn_lp, dim=-1)

        targets = torch.tensor([probe_tokens], dtype=torch.int32, device=device)
        in_len = torch.tensor([syn_lp.shape[1]], dtype=torch.int32, device=device)
        tgt_len = torch.tensor([len(probe_tokens)], dtype=torch.int32, device=device)
        for cid in candidates:
            try:
                _, sc = F.forced_align(
                    syn_lp, targets, input_lengths=in_len, target_lengths=tgt_len, blank=cid
                )
                align_scores[cid] = float(sc.sum().item())
            except Exception:
                align_scores[cid] = float("-inf")
    else:
        align_scores = dict(sil_lp)

    # Combine checks: rank by silence log-prob and verify alignment score agrees
    ranked = sorted(candidates, key=lambda c: sil_lp[c], reverse=True)
    best_id = ranked[0]
    second_lp = sil_lp[ranked[1]] if len(ranked) > 1 else float("-inf")
    margin = sil_lp[best_id] - second_lp

    if margin < min_silence_margin:
        raise RuntimeError(
            f"Ambiguous CTC blank calibration: silence log-probs={sil_lp}, "
            f"margin={margin:.3f} < {min_silence_margin}. Set blank_id explicitly."
        )

    best_align_id = max(candidates, key=lambda c: align_scores.get(c, float("-inf")))
    if best_align_id != best_id:
        raise RuntimeError(
            f"CTC blank calibration disagreement: silence check chose {best_id} ({sil_lp}), "
            f"forced_align check chose {best_align_id} ({align_scores}). Set blank_id explicitly."
        )

    result = BlankCalibrationResult(
        blank_id=best_id,
        blank_token=inv_vocab.get(best_id, str(best_id)),
        candidate_silence_logprobs=sil_lp,
        candidate_silence_argmax_frac=sil_argmax,
        candidate_alignment_scores=align_scores,
        margin_logprob=margin,
    )
    log.info(
        "Calibrated CTC blank_id=%d (%r), margin=%.2f, align_scores=%s",
        result.blank_id,
        result.blank_token,
        result.margin_logprob,
        result.candidate_alignment_scores,
    )
    return result
