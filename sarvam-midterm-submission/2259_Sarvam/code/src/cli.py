from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import yaml

from src.pipeline import run

log = logging.getLogger("bill_cipher")


def _load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="bill-cipher",
        description="Hindi audio pipeline: preprocess -> ASR -> align -> punctuate (Cadence) -> T2T translation -> JSON",
    )
    parser.add_argument("input_dir", type=Path, help="Directory of audio clips")
    parser.add_argument("output_dir", type=Path, help="Directory for JSON outputs")
    parser.add_argument(
        "--config", type=Path, default=Path("config.yaml"),
        help="Path to config file (default: config.yaml)",
    )
    parser.add_argument(
        "--asr", type=str, default=None,
        help="Override ASR model to use ('indic_transcribe')",
    )
    parser.add_argument(
        "--cadence-model", type=str, default=None,
        help="Cadence model variant or weights path ('Cadence' or 'Cadence-Fast')",
    )
    parser.add_argument("--with-t2t", action="store_true", help="Enable T2T English translation stage")
    parser.add_argument(
        "--no-llm", action="store_true",
        help="Disable LLM calls and SimAlign, using IndicTrans2 NMT only",
    )
    parser.add_argument(
        "--t2t", type=str, default=None,
        help="Override T2T translation model ('indictrans2' or 'indictrans_llm')",
    )
    parser.add_argument(
        "--manifest", type=Path, default=None,
        help="Path to isolated dataset manifest JSON/JSONL",
    )
    parser.add_argument(
        "--staged",
        action="store_true",
        help="Run pipeline in memory-efficient staged phases (ASR -> Cadence -> IndicTrans2) to fit in <=8GB VRAM",
    )
    parser.add_argument("--overwrite", "--force", action="store_true", help="Force re-processing of clips even if output JSON exists")
    parser.add_argument(
        "--num-shards", type=int, default=1,
        help="Total number of parallel worker shards across GPUs or nodes (default: 1)",
    )
    parser.add_argument(
        "--shard-id", type=int, default=0,
        help="Zero-based shard index for this worker process (0 to num-shards - 1, default: 0)",
    )
    parser.add_argument(
        "--push-hf", nargs="?", const="", default=None, metavar="REPO",
        help="After the run, upload manifest.jsonl + metrics.csv to a private HF dataset repo "
             "(default repo: $HF_OUTPUT_REPO)",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if not args.input_dir.is_dir():
        log.error("Input directory does not exist: %s", args.input_dir)
        sys.exit(1)

    cfg = _load_config(args.config) if args.config.exists() else {}
    asr_cfg = cfg.get("asr", {})
    aligner_cfg = cfg.get("aligner", {})
    punct_cfg = cfg.get("punctuation", {})
    t2t_cfg = cfg.get("t2t", {})

    if args.no_llm:
        os.environ["BILL_CIPHER_DISABLE_LLM"] = "1"

    t2t_name = None
    t2t_params = {}
    if args.t2t:
        t2t_name = args.t2t
        t2t_params = t2t_cfg.get("params", {})
    # Translation runs only when asked for: --with-t2t, or t2t.enabled: true in config.
    elif args.with_t2t or t2t_cfg.get("enabled", False):
        if args.no_llm:
            t2t_name = "indictrans2"
        else:
            t2t_name = t2t_cfg.get("name", "indictrans_llm")
        t2t_params = t2t_cfg.get("params", {})

    asr_name = args.asr or asr_cfg.get("name", "indic_transcribe")
    asr_params = asr_cfg.get("params", {})

    punct_name = punct_cfg.get("name", "cadence")
    punct_params = punct_cfg.get("params", {})
    if args.cadence_model:
        punct_params["model"] = args.cadence_model

    run(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        asr_name=asr_name,
        asr_params=asr_params,
        aligner_name=aligner_cfg.get("name", "vakyansh"),
        aligner_params=aligner_cfg.get("params", {}),
        punct_name=punct_name,
        punct_params=punct_params,
        t2t_name=t2t_name,
        t2t_params=t2t_params,
        overwrite=args.overwrite,
        shard_id=args.shard_id,
        num_shards=args.num_shards,
        staged=args.staged,
        manifest_path=args.manifest,
        no_llm=args.no_llm,
    )

    if args.push_hf is not None:
        from scripts.push_to_hf import DEFAULT_REPO, push
        push(args.push_hf or os.getenv("HF_OUTPUT_REPO", DEFAULT_REPO), args.output_dir, Path("dataset"))


if __name__ == "__main__":
    main()
