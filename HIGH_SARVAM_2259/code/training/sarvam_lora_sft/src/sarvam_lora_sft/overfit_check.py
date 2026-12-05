"""Overfit check (team spec step 6): decode the fitted model like the server.

For each of the first N training pairs, the Hindi is fed 80 ms at a time, the
input-EOS marker (codec value 2048) is sent once on the first frame after the
Hindi ends, then silence until the model writes its text EOS (or 30 s). The
check reports when the first English word is emitted against the plan's first
word time (``target_words[0].start`` on the padded clock), whether it is ever
emitted early, and whether / when EOS comes against the padded English end.
The streaming loop mirrors evaluation/run_eval.py's HibikiZeroAdapter, which
follows Kyutai's official server (first-frame reset, input-EOS marker).
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch


def summarise_stream(
    text_tokens_by_step: Sequence[int | None],
    *,
    max_delay: int,
    eos_id: int,
    special_ids: Sequence[int] = (0, 3),
    frame_s: float = 0.08,
) -> dict[str, Any]:
    """First-word and EOS times (s) on the training frame clock.

    LMGen returns the tokens of frame ``step - max_delay`` at ``step``; frame
    times subtract that delay so they compare with the training timeline,
    where English frame t sits next to Hindi frame t.
    """
    first_word = eos = None
    for step, token in enumerate(text_tokens_by_step):
        if token is None:
            continue
        frame = step - max_delay
        if token == eos_id:
            eos = frame
            break
        if first_word is None and token not in special_ids:
            first_word = frame
    return {
        "first_word_s": None if first_word is None else round(first_word * frame_s, 3),
        "eos_s": None if eos is None else round(eos * frame_s, 3),
    }


def overfit_check(
    config: Mapping[str, Any],
    *,
    checkpoint: str,
    limit: int = 20,
    tolerance_s: float = 0.4,
    loaded: Any = None,
) -> dict[str, Any]:
    from safetensors.torch import load_file

    from moshi.models import LMGen

    from .checkpoint import resolve_checkpoint
    from .data import iter_training_pairs, load_mono_float32_wav
    from .manifest import plan_added_seconds
    from .modeling import load_adapter_state_dict
    from .runtime import resolve_device
    from .trainer import _load_model

    device = resolve_device(str(config["model"].get("device", "auto")))
    loaded = loaded or _load_model(config, device)
    root = resolve_checkpoint(checkpoint)
    load_adapter_state_dict(loaded.lm, load_file(str(root / "adapter.safetensors"), device=str(device)))
    # LoRA weights train in float32; decode like the server (all bf16, as the
    # merged checkpoint will be), else float32 LoRA meets bf16 activations.
    import torch

    loaded.lm.to(torch.bfloat16)
    loaded.lm.eval()
    mimi = loaded.mimi
    eos_id = loaded.tokenizer.eos_id()
    gen_config = dict(getattr(getattr(loaded, "checkpoint_info", None), "lm_gen_config", {}) or {})
    lm_gen = LMGen(loaded.lm, cfg_coef=1.0, condition_tensors=None, **gen_config)
    frame = int(mimi.sample_rate / mimi.frame_rate)
    # Streaming state is created and reset in inference mode throughout (the
    # server runs the whole session under no-grad/inference mode too).
    inference = torch.inference_mode()
    inference.__enter__()
    mimi.streaming_forever(1)
    lm_gen.streaming_forever(1)

    rows = []
    for pair in iter_training_pairs(config, limit=limit):
        wav = load_mono_float32_wav(pair.source_audio, sample_rate=int(mimi.sample_rate)).reshape(-1)
        n_frames = int(math.ceil(wav.shape[0] / frame))
        wav = torch.nn.functional.pad(wav, (0, n_frames * frame - wav.shape[0]))
        mimi.reset_streaming()
        lm_gen.reset_streaming()
        tokens: list[int | None] = []
        with torch.inference_mode():
            for step in range(n_frames + int(30.0 / 0.08)):
                chunk = wav[step * frame:(step + 1) * frame] if step < n_frames else torch.zeros(frame)
                codes = mimi.encode(chunk.to(device)[None, None])
                if step == 0:
                    mimi.reset_streaming()  # official server: first frame is "in the past"
                if step == n_frames:
                    codes = torch.full_like(codes, mimi.cardinality)  # input-EOS marker
                out = lm_gen.step(codes[:, :, 0:1])
                token = None if out is None else int(out[0, 0, 0].item())
                tokens.append(token)
                if token == eos_id:
                    break
        times = summarise_stream(tokens, max_delay=lm_gen.max_delay, eos_id=eos_id)
        planned = float(pair.target_words[0].start) if pair.target_words else None
        plan = getattr(pair, "target_plan", None)
        target_len = load_mono_float32_wav(pair.target_audio).shape[-1] / 24_000
        padded_end = round(target_len + plan_added_seconds(plan), 3)
        first = times["first_word_s"]
        rows.append(
            {
                "pair_id": pair.pair_id,
                "planned_first_word_s": planned,
                "decoded_first_word_s": first,
                "first_word_error_s": None if first is None or planned is None else round(first - planned, 3),
                "first_word_too_early": bool(
                    first is not None and planned is not None and first < planned - tolerance_s
                ),
                "eos_s": times["eos_s"],
                "planned_english_end_s": padded_end,
                "hindi_end_s": round(n_frames * 0.08, 3),
                "eos_emitted": times["eos_s"] is not None,
            }
        )
    inference.__exit__(None, None, None)
    errors = [abs(r["first_word_error_s"]) for r in rows if r["first_word_error_s"] is not None]
    summary = {
        "checkpoint": str(root),
        "pairs": len(rows),
        "eos_emitted": sum(r["eos_emitted"] for r in rows),
        "first_word_too_early": sum(r["first_word_too_early"] for r in rows),
        "median_abs_first_word_error_s": statistics.median(errors) if errors else None,
        "tolerance_s": tolerance_s,
        "pass": bool(rows)
        and all(r["eos_emitted"] for r in rows)
        and not any(r["first_word_too_early"] for r in rows),
        "rows": rows,
    }
    out = Path(config["checkpoint"]["output_dir"]).expanduser() / "diagnostics" / "overfit_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["written_to"] = str(out)
    return summary
