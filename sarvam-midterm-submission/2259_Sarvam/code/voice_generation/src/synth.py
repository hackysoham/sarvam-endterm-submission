"""Synthesis engine: generates, trims, verifies, filters, and logs clips."""
from __future__ import annotations

import time
import zlib
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .audio.checks import check_speaking_rate, is_silent_or_invalid_len, trim_silence_and_tails
from .audio.convert import read_audio, write_wav16
from .quality.keep_rule import decide
from .quality.speaker import check_speaker_similarity
from .schema import build_record, read_jsonl, write_jsonl
from .text.match import check_clip
from .text.normalize import chunk_digit_words
from .voices.assign import assign_voices
from .voices.bank import Reference


def stable_seed(*parts: Any) -> int:
    """Deterministic 31-bit integer seed computed via crc32."""
    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8")) % (2**31)


def _field(item: Any, name: str, default: Any = None) -> Any:
    """Read a sentence field from a Sentence object or a plain dict.

    Dicts are checked first: a dict has a built-in .keys method, which must not be
    mistaken for its "keys" field.
    """
    if isinstance(item, dict):
        return item[name] if default is None else item.get(name, default)
    return getattr(item, name)


def parse_shard(shard_str: str | None) -> tuple[int, int] | None:
    """Parse 'i/n' sharding string into (i, n) tuple (1-indexed)."""
    if not shard_str:
        return None
    parts = shard_str.strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid shard format: '{shard_str}' (expected 'i/n', e.g. '1/4')")
    i, n = int(parts[0]), int(parts[1])
    if i < 1 or i > n:
        raise ValueError(f"Shard index {i} out of bounds for total shards {n}")
    return i, n


def run_synthesis(
    cfg: Any,
    sentences: Sequence[Any],
    refs: Sequence[Reference],
    synth: Any,
    asr: Any,
    out_dir: str | Path,
    per_sentence: int = 1,
    balance_by: str = "speaker",
    limit: int | None = None,
    shard: str | None = None,
    progress: Callable[[str], None] | None = print,
    retry_failed: bool = False,
) -> dict[str, Any]:
    """Execute synthesis loop with retries, ASR verification, and attempt logging.

    Resumable: clips already in synth_manifest.jsonl are skipped, and so are pairs already in
    failed.jsonl (they used up all attempts) unless retry_failed=True.
    """
    out = Path(out_dir)
    audio_dir = out / "audio"
    rej_dir = out / "rejected"
    manifest_p = out / "synth_manifest.jsonl"
    attempts_p = out / "attempts.jsonl"
    failed_p = out / "failed.jsonl"

    out.mkdir(parents=True, exist_ok=True)
    if cfg.save_rejected:
        rej_dir.mkdir(parents=True, exist_ok=True)

    existing_records = read_jsonl(manifest_p)
    done_ids = {r["id"] for r in existing_records if "id" in r}
    accumulated_dur = sum(float(r.get("duration", 0.0)) for r in existing_records)
    failed_ids = {r["id"] for r in read_jsonl(failed_p) if "id" in r}

    pairs = assign_voices(sentences, refs, per_sentence=per_sentence, balance_by=balance_by, seed=cfg.seed_base)

    shard_info = parse_shard(shard)
    if shard_info:
        shard_idx, num_shards = shard_info
        pairs = [p for idx, p in enumerate(pairs) if idx % num_shards == (shard_idx - 1)]

    if limit is not None:
        pairs = pairs[:limit]

    stats: dict[str, Any] = {
        "pairs": len(pairs),
        "kept": 0,
        "failed": 0,
        "skipped": 0,
        "skipped_failed": 0,
        "attempts": 0,
        "first_try": 0,
        "rejection_reasons": {},
        "total_audio_sec": 0.0,
    }

    max_hours_sec = cfg.max_hours * 3600.0 * 0.98  # Stop at 98% of max_hours

    tts_info = synth.info() if hasattr(synth, "info") else {"name": getattr(synth, "name", "unknown")}
    model_tag = f"{synth.name}:{getattr(synth, 'model_name', '')}"
    is_fake = getattr(synth, "name", "") == "fake"

    # Pre-cache reference voice clone prompts if supported (massive GPU time saver)
    if hasattr(synth, "precache_prompts"):
        skip_ids = done_ids if retry_failed else done_ids | failed_ids
        pending_pairs = [p for p in pairs if f"rec-{_field(p[0], 'id')}-{p[1].id}" not in skip_ids]
        unique_refs = list({v.id: v for _, v in pending_pairs}.values())
        if unique_refs:
            if progress:
                progress(f"Pre-caching voice clone prompts for {len(unique_refs)} distinct references...")
            synth.precache_prompts(unique_refs)

    # Attempt log buffer to minimize filesystem open/close thrashing
    attempt_buffer: list[dict[str, Any]] = []

    def flush_attempts() -> None:
        if attempt_buffer:
            write_jsonl(attempts_p, attempt_buffer, append=True)
            attempt_buffer.clear()

    try:
        for n, (s_item, voice) in enumerate(pairs, 1):
            if accumulated_dur >= max_hours_sec:
                if progress:
                    progress(f"Reached 98% of max hours limit ({cfg.max_hours}h). Stopping generation.")
                break

            # Handle sentence object or dict
            s_id = _field(s_item, "id")
            s_text = _field(s_item, "text")
            s_keys = _field(s_item, "keys", [])
            s_category = _field(s_item, "category", "plain")
            s_corpus = _field(s_item, "corpus", cfg.corpus_name)

            rec_id = f"rec-{s_id}-{voice.id}"
            if rec_id in done_ids:
                stats["skipped"] += 1
                continue
            if rec_id in failed_ids and not retry_failed:
                stats["skipped_failed"] += 1
                continue

            # Optional digit chunking for TTS input only
            tts_text = chunk_digit_words(s_text, cfg.digit_chunk) if cfg.digit_chunk > 0 else s_text

            kept = False
            for attempt in range(cfg.max_attempts):
                seed = stable_seed(cfg.seed_base, s_id, voice.id, attempt)
                stats["attempts"] += 1
                t0 = time.time()

                # 1. Synthesize audio with OOM resilience
                synth_err = None
                try:
                    y_raw = synth.synthesize(tts_text, voice.file, voice.text, seed=seed)
                except Exception as e:
                    synth_err = f"{type(e).__name__}: {e}"
                    try:
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
                    time.sleep(0.5)
                    y_raw = None

                gen_sec = time.time() - t0

                if y_raw is None or len(y_raw) == 0 or not np.isfinite(y_raw).all():
                    silent_or_bad = True
                    len_reason = f"synthesis error: {synth_err.split(':')[0]}" if synth_err else "synthesized audio is empty or non-finite"
                    dur = 0.0
                    y = np.zeros(0, dtype=np.float32)
                else:
                    # 2. Trim low-level tails and lead-ins BEFORE ASR check
                    y = trim_silence_and_tails(
                        y_raw,
                        sr=cfg.sample_rate,
                        db_thresh=cfg.trim_speech_db,
                        margin_ms=cfg.trim_margin_ms,
                        # No truncation here: a clip over the limit is rejected below instead of
                        # being cut mid-word (a cut clip can never pass the ASR check anyway).
                        max_sec=None,
                    )
                    dur = len(y) / cfg.sample_rate
                    # 3. Audio sanity and rate checks
                    silent_or_bad, len_reason = is_silent_or_invalid_len(y, cfg.sample_rate, min_sec=0.3, max_sec=cfg.max_clip_sec)
                rate_ok = True
                rate_ratio = 1.0
                rate_reason = "ok"
                if not silent_or_bad and voice.duration > 0 and not is_fake:
                    rate_ok, rate_ratio, rate_reason = check_speaking_rate(
                        s_text, dur, voice.text, voice.duration, bounds=cfg.rate_ratio_bounds,
                        lead_tail_silence_sec=0.15,  # the 50 ms + 100 ms digital silence added by trimming
                    )

                chk = None
                if silent_or_bad:
                    keep, reason = False, len_reason
                elif not rate_ok:
                    keep, reason = False, rate_reason
                else:
                    # 4. ASR verification check
                    hyp = asr.transcribe(y, cfg.sample_rate)
                    chk = check_clip(s_text, s_keys, hyp, fuzzy=cfg.fuzzy)
                    # 5. Keep rule decision
                    keep, reason = decide(chk, cfg.cer_limit, cfg.cer_limit_no_keys)

                    # 6. Optional WavLM speaker similarity check
                    spk_sim = None
                    if keep and cfg.min_speaker_similarity is not None:
                        try:
                            spk_ok, sim_val = check_speaker_similarity(
                                y, sr=cfg.sample_rate, threshold=cfg.min_speaker_similarity, ref_path=voice.file
                            )
                            spk_sim = float(sim_val)
                        except Exception as e:  # a model error must not abort the whole run
                            spk_ok, spk_sim = False, float("nan")
                            synth_err = f"speaker check {type(e).__name__}: {e}"
                        if not spk_ok:
                            keep = False
                            reason = f"speaker similarity {spk_sim:.3f} < floor {cfg.min_speaker_similarity}"

                # Buffer attempt log entry
                attempt_buffer.append(
                    {
                        "id": rec_id,
                        "sentence_id": s_id,
                        "voice_id": voice.id,
                        "attempt": attempt,
                        "seed": seed,
                        "kept": keep,
                        "reason": reason,
                        "audio_sec": round(dur, 3),
                        "gen_sec": round(gen_sec, 3),
                        "cer": None if chk is None else round(chk["cer"], 4),
                        "keys_found": None if chk is None else chk["keys_found"],
                        "keys_total": None if chk is None else chk["keys_total"],
                        "hyp": None if chk is None else chk["hyp"],
                        "error": synth_err,
                    }
                )
                if len(attempt_buffer) >= 10:
                    flush_attempts()

                if keep:
                    rel = f"audio/{rec_id}.wav"
                    write_wav16(out / rel, y, cfg.sample_rate)
                    rec = build_record(
                        rec_id=rec_id,
                        audio_rel=rel,
                        duration=dur,
                        speaker_id=voice.speaker,
                        hi_text=s_text,
                        corpus=s_corpus,
                        source_file=rel,
                        model=model_tag,
                        voice=voice.id,
                        extra={
                            "seed": seed,
                            "attempt": attempt + 1,
                            "category": s_category,
                            "sentence_id": s_id,
                            "voice_id": voice.id,
                            "asr_text": chk["hyp"] if chk else None,
                            "cer": None if chk is None else round(chk["cer"], 4),
                            "wer": None if chk is None else (round(float(chk["wer"]), 4) if np.isfinite(chk["wer"]) else None),
                            "speaking_rate_ratio": round(float(rate_ratio), 4) if rate_ratio is not None else None,
                            "speaker_similarity": round(float(spk_sim), 4) if spk_sim is not None and np.isfinite(spk_sim) else None,
                            "gen_sec": round(gen_sec, 3),
                            "status": "PASS",
                            "filter_reason": reason,
                            "tts": tts_info,
                            "ref_text_source": voice.text_source,
                        },
                    )
                    write_jsonl(manifest_p, [rec], append=True)
                    accumulated_dur += dur
                    stats["kept"] += 1
                    stats["first_try"] += attempt == 0
                    stats["total_audio_sec"] += dur
                    kept = True
                    break
                else:
                    stats["rejection_reasons"][reason] = stats["rejection_reasons"].get(reason, 0) + 1
                    if cfg.save_rejected:
                        rej_rel = f"rejected/{rec_id}_a{attempt}.wav"
                        write_wav16(out / rej_rel, y, cfg.sample_rate)

            if not kept and rec_id not in failed_ids:
                failed_ids.add(rec_id)
                write_jsonl(
                    failed_p,
                    [{"id": rec_id, "sentence_id": s_id, "voice_id": voice.id, "text": s_text}],
                    append=True,
                )
            if not kept:
                stats["failed"] += 1

            if progress and n % 5 == 0:
                progress(f"{n}/{len(pairs)} pairs | kept {stats['kept']} | failed {stats['failed']} | audio {accumulated_dur/3600:.2f}h")
    finally:
        # Also on crash/Ctrl+C, so the attempt log never silently loses up to 9 rows
        flush_attempts()

    done_total = stats["kept"] + stats["failed"]
    stats["first_try_rate"] = round(stats["first_try"] / done_total, 3) if done_total else None
    stats["attempts_per_kept"] = round(stats["attempts"] / stats["kept"], 3) if stats["kept"] else None
    return stats
