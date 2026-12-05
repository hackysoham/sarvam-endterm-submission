"""Command-line entry point for building the pinned 2,000-pair manifest."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .pair_selection import PairSelectionError, prepare_pair_manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sarvam-lora-select-pairs",
        description=(
            "Join local Hindi and corrected-English metadata by id, validate word "
            "alignment spans, and write a reproducible random sample."
        ),
    )
    parser.add_argument("--hindi-manifest", required=True)
    parser.add_argument("--english-metadata-dir", required=True)
    parser.add_argument("--english-alignments-dir", required=True)
    parser.add_argument("--english-alignment-manifest", required=True)
    parser.add_argument("--english-synthesis-config", required=True)
    parser.add_argument("--part-a-revision", required=True)
    parser.add_argument("--part-b-revision", required=True)
    parser.add_argument(
        "--sample-size",
        default="2000",
        help="number of pairs to keep, or 'all' for every eligible pair",
    )
    parser.add_argument(
        "--word-span-policy",
        choices=("strict", "repair"),
        default="strict",
        help="'repair' widens zero-width/overrunning span ends instead of dropping the record",
    )
    parser.add_argument("--min-repaired-span-seconds", type=float, default=0.04)
    parser.add_argument(
        "--causal-filter",
        action="store_true",
        help="drop pairs whose English starts or ends before the Hindi speech (needs hi_words)",
    )
    parser.add_argument("--causal-margin-seconds", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing generated manifest and its summary sidecar",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if str(args.sample_size).lower() == "all":
        sample_size = None
    else:
        try:
            sample_size = int(args.sample_size)
        except ValueError:
            print("error: --sample-size must be an integer or 'all'", file=sys.stderr)
            return 2
    try:
        summary = prepare_pair_manifest(
            hindi_manifest=args.hindi_manifest,
            english_metadata_dir=args.english_metadata_dir,
            english_alignments_dir=args.english_alignments_dir,
            english_alignment_manifest=args.english_alignment_manifest,
            english_synthesis_config=args.english_synthesis_config,
            output_path=args.output,
            part_a_revision=args.part_a_revision,
            part_b_revision=args.part_b_revision,
            sample_size=sample_size,
            seed=args.seed,
            overwrite=args.overwrite,
            word_span_policy=args.word_span_policy,
            min_repaired_span_seconds=args.min_repaired_span_seconds,
            causal_filter=args.causal_filter,
            causal_margin_seconds=args.causal_margin_seconds,
        )
    except (OSError, PairSelectionError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    report = {
        "output": summary["output"],
        "source_dataset": {
            "repo_id": summary["source_dataset"]["repo_id"],
            "revision": summary["source_dataset"]["revision"],
            "records": summary["source_dataset"]["records"],
        },
        "target_dataset": {
            "repo_id": summary["target_dataset"]["repo_id"],
            "revision": summary["target_dataset"]["revision"],
            "metadata_records": summary["target_dataset"]["metadata_records"],
            "alignment_records": summary["target_dataset"]["alignment_records"],
        },
        "join": summary["join"],
        "selection": {
            key: value
            for key, value in summary["selection"].items()
            if key != "selected_ids"
        },
        "selection_options": summary["selection_options"],
        "word_span_repairs": summary["word_span_repairs"],
        "exclusion_counts_nonexclusive": summary["exclusion_counts_nonexclusive"],
        "audio_validation": summary["audio_validation"],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
