"""Pipeline orchestrator: text rules -> voice assignment -> synth -> compose -> validate -> report."""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .audio.compose import compose_sessions
from .config import Config, load_config
from .registry import get_asr, get_text_source, get_tts
from .schema import read_jsonl, validate_manifest, write_jsonl
from .synth import parse_shard, run_synthesis
from .text.rules import text_issues
from .voices.assign import assign_voices
from .voices.bank import load_bank


def get_library_versions() -> dict[str, str]:
    """Capture runtime environment versions for reproducibility (PS hard rule)."""
    versions = {"python": sys.version.split()[0]}
    for pkg in ("torch", "transformers", "omnivoice", "soundfile", "numpy", "scipy", "jiwer", "rapidfuzz", "datasets"):
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[pkg] = "not installed"
    return versions


def run_pipeline(
    cfg: Config | None = None,
    sentences_path: str | Path | None = None,
    bank_path: str | Path | None = None,
    out_dir: str | Path = "outputs",
    per_sentence: int = 1,
    limit: int | None = None,
    max_hours: float | None = None,
    shard: str | None = None,
    no_compose: bool = False,
    strict: bool = False,
    dry_run: bool = False,
    synth: Any = None,
    asr: Any = None,
    retry_failed: bool = False,
) -> dict[str, Any]:
    """Execute complete end-to-end data pipeline."""
    if cfg is None:
        cfg = load_config()

    if max_hours is not None:
        cfg.max_hours = float(max_hours)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Archive run environment info
    run_info = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": asdict(cfg),
        "versions": get_library_versions(),
    }
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")

    # 2. Text source loading
    s_path = sentences_path or cfg.text_source.path
    source_cls = get_text_source(cfg.text_source.name)
    source_instance = source_cls(s_path, default_corpus=cfg.corpus_name)
    all_sentences = list(source_instance.sentences())

    # 3. PS text rules validation
    valid_sentences = []
    invalid_sentences = []
    for s in all_sentences:
        issues = text_issues(s.text)
        if issues:
            invalid_sentences.append({"id": s.id, "text": s.text, "issues": issues})
        else:
            valid_sentences.append(s)

    if invalid_sentences:
        write_jsonl(out / "invalid_sentences.jsonl", invalid_sentences)
        print(f"Warning: {len(invalid_sentences)} sentences violated PS text rules (saved to invalid_sentences.jsonl).")
        if strict:
            raise ValueError(f"Strict mode enabled: aborting due to {len(invalid_sentences)} invalid sentences.")

    if not valid_sentences:
        raise ValueError("No valid sentences remaining to synthesize.")

    # 4. Reference voice bank loading
    b_path = bank_path or cfg.bank
    refs = load_bank(b_path)

    # 5. Dry-run voice assignment preview
    if dry_run:
        pairs = assign_voices(valid_sentences, refs, per_sentence=per_sentence, balance_by="speaker", seed=cfg.seed_base)
        if limit is not None:
            pairs = pairs[:limit]
        print(f"\n--- Voice Assignment Preview (Dry-Run) ---")
        print(f"Valid Sentences: {len(valid_sentences)}")
        print(f"Bank Voices    : {len(refs)}")
        print(f"Total Pairs    : {len(pairs)}")
        speaker_dist: dict[str, int] = {}
        for _, v in pairs:
            speaker_dist[v.speaker] = speaker_dist.get(v.speaker, 0) + 1
        print(f"Distinct Speakers in Run: {len(speaker_dist)}")
        print(f"Clips per speaker range : min {min(speaker_dist.values())}, max {max(speaker_dist.values())}")
        print("------------------------------------------\n")
        return {"dry_run": True, "pairs": len(pairs), "speakers": len(speaker_dist)}

    # 6. Initialize models if not passed
    if synth is None:
        tts_cls = get_tts(cfg.tts.name)
        synth = tts_cls(model_name=cfg.tts.model, device=cfg.tts.device)

    if asr is None:
        asr_cls = get_asr(cfg.asr.name)
        asr = asr_cls(model_name=cfg.asr.model, language=cfg.asr.language, device=cfg.asr.device)

    # 7. Synthesis execution stage
    synth_dir = out / "single_clips"
    synth_stats = run_synthesis(
        cfg=cfg,
        sentences=valid_sentences,
        refs=refs,
        synth=synth,
        asr=asr,
        out_dir=synth_dir,
        per_sentence=per_sentence,
        balance_by="speaker",
        limit=limit,
        shard=shard,
        retry_failed=retry_failed,
    )

    # 8. Composition & Output Dataset Stage
    dataset_dir = out / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = dataset_dir / "manifest.jsonl"

    single_manifest_p = synth_dir / "synth_manifest.jsonl"
    single_records = read_jsonl(single_manifest_p)

    if not no_compose and single_records:
        # Join into 10-30 s sessions with 350 ms digital silence
        for r in single_records:
            r["audio_path"] = synth_dir / r["audio"]
        composed_records = compose_sessions(
            single_clips=single_records,
            out_audio_dir=dataset_dir / "audio",
            gap_ms=cfg.gap_ms,
            min_sec=cfg.session_sec[0],
            max_sec=cfg.session_sec[1],
            hard_max_sec=cfg.max_clip_sec,
            sample_rate=cfg.sample_rate,
            # Shards compose separately; tag ids so merged shards never collide (ses-<spk>-s1of4-0001)
            id_tag="s{}of{}".format(*parse_shard(shard)) if shard else "",
        )
        write_jsonl(manifest_path, composed_records)
    else:
        # Keep single clips directly
        dataset_audio = dataset_dir / "audio"
        dataset_audio.mkdir(parents=True, exist_ok=True)

        final_records = []
        for r in single_records:
            src_audio = synth_dir / r["audio"]
            dst_audio = dataset_audio / Path(r["audio"]).name
            if src_audio.exists():
                try:
                    if dst_audio.exists():
                        dst_audio.unlink()
                    os.link(src_audio, dst_audio)
                except Exception:
                    shutil.copy2(src_audio, dst_audio)
            r_copy = dict(r)
            r_copy["audio"] = f"audio/{dst_audio.name}"
            final_records.append(r_copy)
        write_jsonl(manifest_path, final_records)

    # 9. Schema & PS Rules Validation
    val_report = validate_manifest(
        manifest_path,
        audio_root=dataset_dir,
        stage="synth",
        sample_rate=cfg.sample_rate,
        min_sec=cfg.session_sec[0] if not no_compose else None,
        max_sec=cfg.max_clip_sec,
    )

    # 10. Write REPORT.md and report.json
    report_data = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "synth_stats": synth_stats,
        "dataset": {
            "records": val_report["records"],
            "hours": val_report["hours"],
            "issues": val_report["issues"],
        },
    }
    (out / "report.json").write_text(json.dumps(report_data, indent=2), encoding="utf-8")

    report_md = f"""# Mr. Meeseks - Pipeline Run Report

- **Run Timestamp**: {report_data['timestamp']}
- **Total Dataset Hours**: {val_report['hours']:.4f} h (PS max 200 h)
- **Final Manifest Records**: {val_report['records']} clips
- **Validation Issues**: {len(val_report['issues'])}

## Synthesis Quality & Efficiency
- **Pairs Attempted**: {synth_stats['pairs']}
- **Clips Kept**: {synth_stats['kept']}
- **Clips Failed**: {synth_stats['failed']}
- **Pairs Skipped (Resumed)**: {synth_stats['skipped']}
- **Pairs Skipped (Failed Earlier, use --retry-failed)**: {synth_stats.get('skipped_failed', 0)}
- **Total Attempts**: {synth_stats['attempts']}
- **Attempts per Kept Clip**: {synth_stats['attempts_per_kept']}
- **First-Try Pass Rate**: {round((synth_stats.get('first_try_rate') or 0.0) * 100, 1)}%

## Filter Rejection Reasons
| Reason | Count |
|---|---|
"""
    for reason, cnt in synth_stats.get("rejection_reasons", {}).items():
        report_md += f"| {reason} | {cnt} |\n"

    report_md += f"""
## Schema & Audio Compliance
- **Mono 16-bit 24 kHz WAV, duration <= 60s, sentence-final punctuation & script rules**: {"Verified" if not val_report["issues"] else f"FAILED ({len(val_report['issues'])} issues, listed below)"}
- **Issues Found**: {len(val_report['issues'])}
"""
    if val_report["issues"]:
        report_md += "\n### Issues List:\n"
        for iss in val_report["issues"][:20]:
            report_md += f"- {iss}\n"

    (out / "REPORT.md").write_text(report_md, encoding="utf-8")
    print(f"\nPipeline finished: {val_report['records']} clips, {val_report['hours']:.3f} hours.")
    print(f"Report written to {out / 'REPORT.md'}")
    return report_data
