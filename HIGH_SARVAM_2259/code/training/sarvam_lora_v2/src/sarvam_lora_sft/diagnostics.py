"""v1 diagnostics: learning-rate sweep and base-model end-marker check."""

from __future__ import annotations

import copy
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from . import token_cache
from .config import apply_cli_overrides


# --------------------------------------------------------------------------- LR sweep
def choose_learning_rate(
    results: Sequence[Mapping[str, Any]], *, tolerance: float = 0.01
) -> dict[str, Any]:
    """Lowest validation loss wins; a lower LR within ``tolerance`` (relative) is preferred.

    Short runs favour higher LRs, so when two values are this close the lower,
    safer one is chosen. Values whose validation loss is worse than the
    unchanged model (step 0) are marked unstable and never chosen.
    """
    usable = [r for r in results if r.get("val_total_loss") is not None and not r.get("unstable")]
    if not usable:
        raise ValueError("No learning rate produced a usable validation loss")
    best = min(usable, key=lambda r: r["val_total_loss"])
    chosen = best
    for candidate in sorted(usable, key=lambda r: r["learning_rate"]):
        if candidate["learning_rate"] >= best["learning_rate"]:
            break
        if candidate["val_total_loss"] <= best["val_total_loss"] * (1 + tolerance):
            chosen = candidate
            break
    values = sorted(r["learning_rate"] for r in results)
    advice = "inside tested range"
    if chosen["learning_rate"] == values[-1]:
        advice = f"winner is the highest value; also test {chosen['learning_rate'] * 2:g}"
    elif chosen["learning_rate"] == values[0]:
        advice = f"winner is the lowest value; also test {chosen['learning_rate'] / 2:g}"
    return {"learning_rate": chosen["learning_rate"], "best_raw": best["learning_rate"], "advice": advice}


def lr_sweep(
    config: Mapping[str, Any],
    *,
    values: Sequence[float] = (2e-6, 1e-5, 3e-5),
    steps: int = 150,
    loaded_factory: Any = None,
) -> dict[str, Any]:
    """Train ``steps`` steps from the unchanged model at each LR and compare validation loss."""
    from .trainer import train

    validation = dict(config.get("validation") or {})
    if not validation.get("enabled"):
        raise ValueError("lr-sweep needs validation.enabled: true (it ranks values by validation loss)")
    root = Path(config["checkpoint"]["output_dir"]).expanduser() / "lr_sweep"
    results: list[dict[str, Any]] = []
    baseline: float | None = None
    for index, value in enumerate(values):
        run_config = apply_cli_overrides(
            dict(config),
            max_steps=int(steps),
            learning_rate=float(value),
            output_dir=str(root / f"lr_{value:g}"),
        )
        run_config["validation"] = {
            **validation,
            "every_steps": int(steps),
            # Step-0 validation is the unchanged model; measure it once.
            "at_start": index == 0,
        }
        run_config["checkpoint"]["keep_last"] = 1
        run_config["checkpoint"]["resume"] = None
        wandb = dict(run_config.get("wandb") or {})
        if wandb:
            wandb.update(group="lr-sweep", run_name=f"lr-{value:g}")
            run_config["wandb"] = wandb
        loaded = loaded_factory() if loaded_factory is not None else None
        outcome = train(run_config, loaded=loaded)
        validations = _read_validation(Path(run_config["checkpoint"]["output_dir"]), outcome)
        if index == 0:
            start = [row for row in validations if int(row["global_step"]) == 0]
            baseline = float(start[0]["total_loss"]) if start else None
        final = outcome.get("last_validation") or {}
        val_loss = final.get("total_loss")
        results.append(
            {
                "learning_rate": float(value),
                "steps": int(steps),
                "val_total_loss": val_loss,
                "val_text_loss": final.get("text_loss"),
                "val_audio_loss": final.get("audio_loss"),
                "unstable": (
                    val_loss is None
                    or not math.isfinite(float(val_loss))
                    or (baseline is not None and float(val_loss) > baseline)
                ),
                "output_dir": run_config["checkpoint"]["output_dir"],
            }
        )
    decision = choose_learning_rate(results)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_model_val_total_loss": baseline,
        "results": results,
        "decision": decision,
        "rule": "lowest validation loss; prefer a lower LR within 1%; unstable = worse than base",
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "sweep_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _read_validation(output_dir: Path, outcome: Mapping[str, Any]) -> list[dict[str, Any]]:
    path = output_dir / "logs" / "validation.jsonl"
    if not path.is_file():
        return []
    run_id = None
    metadata = output_dir / "run_metadata.json"
    if metadata.is_file():
        run_id = json.loads(metadata.read_text(encoding="utf-8")).get("run_id")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [row for row in rows if run_id is None or row.get("run_id") == run_id]


# --------------------------------------------------------------------------- marker check
def check_markers(
    config: Mapping[str, Any],
    *,
    limit: int = 20,
    loaded: Any = None,
) -> dict[str, Any]:
    """Does the unchanged base model already expect our text end marker?

    For each cached pair, run the base model (LoRA adapters are exactly zero)
    teacher-forced on our streams and read its predicted probability of the
    text EOS token at the frame where we place it, compared with the average
    EOS probability at the frames where English words are being spoken. High
    probability at our end frame means Sarvam trained the checkpoint with the
    same end-marker convention.
    """
    from .data import iter_training_pairs, sha256_file
    from .runtime import resolve_device
    from .trainer import (
        _asset_revision_fingerprints,
        _autocast_context,
        _cache_metadata,
        _load_model,
        _max_context_frames,
        _stream_config,
        _stream_from_cache,
    )

    device = resolve_device(str(config["model"].get("device", "auto")))
    loaded = loaded or _load_model(config, device)
    lm = loaded.lm
    lm.eval()
    eos_id = loaded.tokenizer.eos_id()
    stream_config = _stream_config(config, lm)
    context = _max_context_frames(config, loaded)
    cache_dir = Path(config["data"]["cache_dir"]).expanduser()
    part_a_hash = sha256_file(config["data"]["part_a_manifest"])
    fingerprints = _asset_revision_fingerprints(config)
    precision = str(config["training"].get("precision", "bf16")).lower()

    rows: list[dict[str, Any]] = []
    for pair in iter_training_pairs(config, limit=limit):
        metadata = _cache_metadata(pair, config, part_a_hash, stream_config, fingerprints)
        entry = token_cache.load_token_cache(cache_dir, metadata)
        if entry is None:
            continue
        stream = _stream_from_cache(pair, entry, loaded, stream_config, context)
        tokens = stream.tokens.unsqueeze(0).to(device)
        with torch.no_grad(), _autocast_context(device, precision):
            output = lm(tokens)
        probs = torch.softmax(output.text_logits[0, 0].float(), dim=-1)
        eos_frame = int(stream.text_eos_frame)
        p_eos = float(probs[eos_frame, eos_id])
        rank = int((probs[eos_frame] > probs[eos_frame, eos_id]).sum().item()) + 1
        speech = [
            frame
            for word in stream.aligned_words
            for frame in range(word.frame_start, word.frame_start + len(word.piece_ids))
            if frame < eos_frame
        ]
        p_eos_in_speech = float(probs[speech, eos_id].mean()) if speech else None
        rows.append(
            {
                "pair_id": pair.pair_id,
                "eos_frame": eos_frame,
                "p_eos_at_end": p_eos,
                "eos_rank_at_end": rank,
                "p_eos_during_speech": p_eos_in_speech,
            }
        )
    if not rows:
        raise ValueError("No cached pairs found; run prepare-tokens first")
    at_end = [r["p_eos_at_end"] for r in rows]
    during = [r["p_eos_during_speech"] for r in rows if r["p_eos_during_speech"] is not None]
    summary = {
        "pairs": len(rows),
        "median_p_eos_at_our_end_frame": statistics.median(at_end),
        "share_eos_top1_at_end": sum(r["eos_rank_at_end"] == 1 for r in rows) / len(rows),
        "share_eos_top5_at_end": sum(r["eos_rank_at_end"] <= 5 for r in rows) / len(rows),
        "median_p_eos_during_speech": statistics.median(during) if during else None,
        "interpretation": (
            "If p_eos at our end frame is far above p_eos during speech (and often top-1/top-5), "
            "the base model already uses the same end-marker convention."
        ),
        "rows": rows,
    }
    out = Path(config["checkpoint"]["output_dir"]).expanduser() / "diagnostics" / "marker_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["written_to"] = str(out)
    return summary
