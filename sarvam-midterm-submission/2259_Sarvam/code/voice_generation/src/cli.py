"""Command line interface for Mr. Meeseks audio pipeline."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .config import load_config
from .pipeline import run_pipeline
from .quality.qa import create_qa_sample, tally_error_rate_bound
from .schema import validate_manifest
from .voices.build import build_bank_from_dataset
from .voices.prepare import prep_refs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="meeseks",
        description="Mr. Meeseks - Modular Hindi voice-cloning pipeline for Speech-to-Speech Translation",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. build-bank
    p_build = subparsers.add_parser("build-bank", help="Build reference bank from Lahaja dataset")
    p_build.add_argument("--out-dir", default="data/bank", help="Output directory for reference WAVs")
    p_build.add_argument("--bank-csv", default="data/bank/bank.csv", help="Output CSV path for bank metadata")
    p_build.add_argument("--speakers", type=int, default=100, help="Target distinct speakers (min 100)")
    p_build.add_argument("--clips-per-speaker", type=int, default=2, help="Clips per speaker (1 or 2)")
    p_build.add_argument("--dry-run", action="store_true", help="Print summary without downloading or writing")

    # 2. prep-refs
    p_prep = subparsers.add_parser("prep-refs", help="Prepare reference clips from own recordings")
    p_prep.add_argument("--table", required=True, help="Path to input metadata CSV (file, text, consent...)")
    p_prep.add_argument("--audio-dir", required=True, help="Directory containing raw audio files")
    p_prep.add_argument("--out-dir", default="data/refs", help="Directory to save converted 24 kHz WAVs")
    p_prep.add_argument("--bank-csv", default="data/bank/bank.csv", help="Bank CSV to append to")

    # 3. run
    p_run = subparsers.add_parser("run", help="Run the synthesis and composition data pipeline")
    p_run.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    p_run.add_argument("--sentences", help="Override sentences input file")
    p_run.add_argument("--bank", help="Override reference voice bank CSV")
    p_run.add_argument("--out-dir", default="outputs", help="Output directory for generated dataset and reports")
    p_run.add_argument("--per-sentence", type=int, default=1, help="Number of distinct voices per sentence")
    p_run.add_argument("--limit", type=int, help="Limit number of (sentence, voice) pairs")
    p_run.add_argument("--max-hours", type=float, help="Override maximum hours limit")
    p_run.add_argument("--shard", help="Shard index/total (e.g. 1/4)")
    p_run.add_argument("--retry-failed", action="store_true", help="Retry pairs that already used all attempts in an earlier run")
    p_run.add_argument("--no-compose", action="store_true", help="Keep single-sentence clips without joining")
    p_run.add_argument("--strict", action="store_true", help="Abort if any sentence violates PS text rules")
    p_run.add_argument("--dry-run", action="store_true", help="Preview voice pairing and distribution")

    # 4. validate
    p_val = subparsers.add_parser("validate", help="Validate a manifest against Problem Statement Section 5.2 rules")
    p_val.add_argument("--manifest", default="outputs/dataset/manifest.jsonl", help="Path to manifest JSONL")
    p_val.add_argument("--audio-root", default="outputs/dataset", help="Audio root directory")
    p_val.add_argument("--stage", choices=["synth", "final"], default="synth", help="Validation stage")

    # 5. qa
    p_qa = subparsers.add_parser("qa", help="Quality assurance listening sheet and error-rate tally")
    qa_sub = p_qa.add_subparsers(dest="qa_command", required=True)

    qa_sample = qa_sub.add_parser("sample", help="Sample >= 60 random clips into HTML listening sheet and CSV")
    qa_sample.add_argument("--manifest", default="outputs/dataset/manifest.jsonl", help="Manifest JSONL path")
    qa_sample.add_argument("--out-dir", default="outputs/qa", help="Directory to save listening sheet")
    qa_sample.add_argument("--size", type=int, default=60, help="Number of clips to audit (min 60)")

    qa_tally = qa_sub.add_parser("tally", help="Calculate statistical error-rate bound from audited CSV")
    qa_tally.add_argument("--csv", default="outputs/qa/qa_sample.csv", help="Path to audit CSV")

    # 6. generate-text
    p_text = subparsers.add_parser("generate-text", help="Generate 12-domain synthetic Hindi text corpus (IndicVoices Level 1)")
    p_text.add_argument("--out", default="data/sentences.jsonl", help="Output JSONL filepath")
    p_text.add_argument("--samples", type=int, default=11500, help="Number of samples to generate (default: 11,500 ~ 60 hours)")
    p_text.add_argument("--workers", type=int, default=4, help="Number of concurrent generation threads")
    p_text.add_argument("--model", default="qwen/qwen-2.5-72b-instruct", help="LLM model (e.g. qwen/qwen-2.5-72b-instruct:free)")
    p_text.add_argument("--base-url", default="https://openrouter.ai/api/v1", help="OpenAI-compatible API base URL")
    p_text.add_argument("--api-key", help="API key(s), comma-separated for multi-key pool (or set OPENROUTER_API_KEY env var)")
    p_text.add_argument("--strict-llm", action="store_true", help="Strictly enforce 100%% LLM generation (waits on rate limits, disables fallback templates)")

    # 7. upload-hf
    p_hf = subparsers.add_parser("upload-hf", help="Format dataset with ordered rec-vc-000001 IDs and upload to Hugging Face")
    p_hf.add_argument("--repo-id", default=os.getenv("HF_VOICES_REPO", "organization/voice-cloning-dataset"), help="Hugging Face repo ID (e.g. $HF_VOICES_REPO)")
    p_hf.add_argument("--source-dir", default="outputs/dataset", help="Directory containing generated audio and manifest.jsonl")
    p_hf.add_argument("--out-dir", default="outputs/voice_cloning_dataset", help="Staged dataset directory")
    p_hf.add_argument("--prefix", default="rec-vc-", help="ID prefix (default: rec-vc- for rec-vc-000001)")
    p_hf.add_argument("--digits", type=int, default=6, help="Digit padding (default: 6 for 000001)")
    p_hf.add_argument("--refs-dir", default="data/bank", help="Directory containing reference voice audio files")
    p_hf.add_argument("--seed-texts", help="Path to seed texts file (CSV or JSONL)")
    p_hf.add_argument("--token", help="Hugging Face write token (or set HF_TOKEN env var)")
    p_hf.add_argument("--public", action="store_true", help="Make repository public (default: private)")
    p_hf.add_argument("--no-upload", action="store_true", help="Stage files locally without uploading to Hub")

    args = parser.parse_args(argv)

    if args.command == "build-bank":
        build_bank_from_dataset(
            out_dir=args.out_dir,
            bank_csv=args.bank_csv,
            target_speakers=args.speakers,
            clips_per_speaker=args.clips_per_speaker,
            dry_run=args.dry_run,
        )
        return 0

    if args.command == "prep-refs":
        prep_refs(
            table_path=args.table,
            audio_dir=args.audio_dir,
            out_dir=args.out_dir,
            bank_csv=args.bank_csv,
        )
        return 0

    if args.command == "run":
        cfg = load_config(args.config)
        run_pipeline(
            cfg=cfg,
            sentences_path=args.sentences,
            bank_path=args.bank,
            out_dir=args.out_dir,
            per_sentence=args.per_sentence,
            limit=args.limit,
            max_hours=args.max_hours,
            shard=args.shard,
            no_compose=args.no_compose,
            strict=args.strict,
            dry_run=args.dry_run,
            retry_failed=args.retry_failed,
        )
        return 0

    if args.command == "validate":
        if not Path(args.manifest).exists():
            print(f"FAILED  : manifest not found: {args.manifest}")
            return 1
        report = validate_manifest(path=args.manifest, audio_root=args.audio_root, stage=args.stage)
        print(f"\n--- Manifest Validation ({args.stage} stage) ---")
        print(f"Records : {report['records']}")
        print(f"Hours   : {report['hours']:.4f} h")
        if report["issues"]:
            print(f"FAILED  : {len(report['issues'])} issues found:")
            for issue in report["issues"][:30]:
                print(f"  - {issue}")
            return 1
        if report["records"] == 0:
            print("FAILED  : manifest has no records.")
            return 1
        print("PASSED  : Manifest strictly complies with Problem Statement rules.\n")
        return 0

    if args.command == "qa":
        if args.qa_command == "sample":
            create_qa_sample(manifest_path=args.manifest, out_dir=args.out_dir, sample_size=args.size)
            return 0
        if args.qa_command == "tally":
            tally_error_rate_bound(csv_path=args.csv)
            return 0

    if args.command == "generate-text":
        from .text_generation import generate_corpus
        import os
        api_key = args.api_key or os.getenv("OPENROUTER_API_KEY") or os.getenv("GROQ_API_KEY")
        generate_corpus(
            output_path=args.out,
            num_samples=args.samples,
            max_workers=args.workers,
            api_key=api_key,
            base_url=args.base_url,
            model=args.model,
            strict_llm=args.strict_llm,
        )
        return 0

    if args.command == "upload-hf":
        from .hf import prepare_hf_dataset, upload_to_hf_hub
        import os

        print(f"\n--- Staging Dataset for Hugging Face ---")
        stats = prepare_hf_dataset(
            source_dir=args.source_dir,
            out_dir=args.out_dir,
            prefix=args.prefix,
            digits=args.digits,
            refs_dir=args.refs_dir,
            seed_texts_file=args.seed_texts,
        )
        print(f"Staged Records : {stats['records']}")
        print(f"Total Duration : {stats.get('total_hours', 0.0):.2f} hours")
        print(f"ID Range       : {stats.get('first_id')} -> {stats.get('last_id')}")
        print(f"Staged Path    : {stats['out_dir']}")
        print(f"Metadata CSV   : {stats.get('metadata_path')}")
        print(f"Seed Texts CSV : {stats.get('seed_texts_path')}")

        if args.no_upload:
            print("(--no-upload flag passed: skipping upload to Hugging Face Hub)\n")
            return 0

        token = args.token or os.getenv("HF_TOKEN")
        print(f"\n--- Uploading to Hugging Face Hub: {args.repo_id} ---")
        try:
            url = upload_to_hf_hub(
                dataset_dir=args.out_dir,
                repo_id=args.repo_id,
                token=token,
                private=not args.public,
            )
            print(f"SUCCESS: Dataset uploaded to {url}\n")
            return 0
        except Exception as e:
            print(f"\nERROR: Upload failed: {e}\n")
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
