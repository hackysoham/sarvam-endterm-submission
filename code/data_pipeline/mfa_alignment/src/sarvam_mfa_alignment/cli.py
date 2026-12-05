"""Command-line entry point for the standalone MFA alignment package."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

from .env import find_env_file, load_tokens
from .pipeline import Config, Pipeline


def _parts(value: str | None) -> tuple[str, ...] | None:
    if value is None or value.strip().lower() in {"", "all", "*"}:
        return None
    parts: list[str] = []
    for token in value.split(","):
        token = token.strip()
        if not token:
            continue
        if token.isdigit():
            token = f"part_{token}"
        if not token.startswith("part_"):
            raise argparse.ArgumentTypeError(
                "parts must be 'all' or a comma-separated list such as 0,1,2"
            )
        parts.append(token)
    return tuple(parts) or None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sarvam-mfa",
        description=(
            "Create Montreal Forced Aligner word/phone alignments for the "
            "Sarvam English clips, then upload part JSONL files to the write repo."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="validate inputs, align selected parts, and upload")
    run.add_argument("--env-file", help="path to .env containing HF_TOKEN1/HF_TOKEN2")
    run.add_argument("--parts", default="all", help="'all' or e.g. 0,1,2; default: all")
    run.add_argument("--max-clips", type=int, help="dry-run first N clips per selected part")
    run.add_argument("--jobs", type=int, default=4, help="MFA/ffmpeg worker count")
    run.add_argument("--work-dir", help="scratch directory (default: /mnt/localssd/$USER/mfa_work)")
    run.add_argument("--output-dir", help="persistent local output directory")
    run.add_argument("--mfa-env", help="micromamba environment containing mfa/ffmpeg")
    run.add_argument("--mfa-root", help="MFA_ROOT_DIR")
    run.add_argument("--overwrite", action="store_true", help="replace remote part files/dictionary")
    run.add_argument("--no-upload", action="store_true", help="dry run without Hub writes")
    run.add_argument(
        "--prepare-only",
        action="store_true",
        help="validate data and create the G2P dictionary, but do not align/upload",
    )
    run.add_argument(
        "--validate-only",
        action="store_true",
        help="check tokens, repo joins, text, and normalization without MFA or uploads",
    )
    run.add_argument(
        "--allow-missing-words",
        action="store_true",
        help="continue if G2P cannot pronounce some transcript words",
    )
    return parser


def _config(args: argparse.Namespace) -> Config:
    username = os.environ.get("USER", "unknown")
    local_ssd = Path("/mnt/localssd")
    work_default = (
        local_ssd / username / "mfa_work"
        if local_ssd.is_dir()
        else Path.home() / "mfa_work"
    )
    work = Path(args.work_dir).expanduser() if args.work_dir else work_default
    output = (
        Path(args.output_dir).expanduser()
        if args.output_dir
        else Path.home() / "mfa_runs"
    )
    mfa_env = (
        Path(args.mfa_env).expanduser()
        if args.mfa_env
        else Path(os.environ.get("MFA_ENV", str(Path.home() / "venvs" / "mfa")))
    )
    mfa_root = (
        Path(args.mfa_root).expanduser()
        if args.mfa_root
        else Path(os.environ.get("MFA_ROOT_DIR", str(Path.home() / ".mfa")))
    )
    return Config(
        work_dir=work,
        output_dir=output,
        mfa_env=mfa_env,
        mfa_root=mfa_root,
        jobs=max(1, int(args.jobs)),
        parts=_parts(args.parts),
        max_clips=args.max_clips,
        overwrite=args.overwrite,
        upload=not args.no_upload,
        prepare_only=args.prepare_only,
        validate_only=args.validate_only,
        allow_missing_words=args.allow_missing_words,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        env_path = find_env_file(args.env_file)
        tokens = load_tokens(env_path)
        config = _config(args)
        if config.max_clips is not None and config.max_clips <= 0:
            raise ValueError("--max-clips must be positive")
        print(f"Environment: {env_path}")
        result = Pipeline(config, tokens).run()
        print("Result:", result)
        return 0
    except (OSError, RuntimeError, ValueError, PermissionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
