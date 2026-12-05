"""Command-line interface for local training-pair preparation and training."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .config import apply_cli_overrides, load_config
from .trainer import (
    inspect_sample,
    prepare_tokens,
    train,
    write_dataset_audit,
    write_timeline_svg,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sarvam-lora")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in (
        "validate", "inspect-sample", "prepare-tokens", "train", "plot-curves",
        "lr-sweep", "check-markers", "export-merged", "evaluate", "overfit-check",
    ):
        command = commands.add_parser(name)
        command.add_argument("--config", required=True, help="resolved training YAML")
        if name in ("prepare-tokens", "train"):
            command.add_argument("--limit", type=int, help="limit work to the first N pairs")
        if name == "inspect-sample":
            selection = command.add_mutually_exclusive_group()
            selection.add_argument("--pair-id", help="inspect this pair ID")
            selection.add_argument("--index", type=int, default=0, help="zero-based row index")
            command.add_argument(
                "--count",
                type=int,
                default=1,
                help="inspect this many contiguous pairs starting at --index/--pair-id",
            )
            command.add_argument("--svg", help="optional output path for a timeline SVG")
        if name == "lr-sweep":
            command.add_argument(
                "--values", type=float, nargs="+", default=[2e-6, 1e-5, 3e-5],
                help="learning rates to compare (default: 2e-6 1e-5 3e-5)",
            )
            command.add_argument("--steps", type=int, default=150, help="steps per value")
        if name == "overfit-check":
            command.add_argument("--checkpoint", required=True, help="checkpoint step dir or latest.txt")
            command.add_argument("--pairs", type=int, default=20, help="number of pairs to decode")
        if name == "evaluate":
            command.add_argument(
                "--checkpoint", default="best",
                help="base | best | latest | <checkpoint step dir> | both (= base and best "
                "on the same test IDs, saved as before/after) (default: best)",
            )
            command.add_argument("--run-name", help="eval run name (default: baseline / <experiment>_<step>)")
        if name == "export-merged":
            command.add_argument("--checkpoint", required=True, help="checkpoint step dir or latest.txt")
            command.add_argument("--out", required=True, help="output model.safetensors path")
            command.add_argument(
                "--no-verify", action="store_true", help="skip the reload-and-compare check"
            )
        if name == "check-markers":
            command.add_argument("--limit", type=int, default=20, help="number of cached pairs to check")
        if name == "plot-curves":
            command.add_argument(
                "--run-id", help="run ID to plot (default: run_metadata.json in the output dir)"
            )
        if name == "train":
            command.add_argument("--dry-run", action="store_true")
            command.add_argument("--max-steps", type=int)
            command.add_argument("--micro-batch", type=int, help="override training.micro_batch_size")
            command.add_argument("--grad-accum", type=int, help="override training.gradient_accumulation_steps")
            command.add_argument("--learning-rate", type=float, help="override training.learning_rate")
            command.add_argument("--output-dir", help="override checkpoint.output_dir")
            command.add_argument(
                "--evaluate-after", action="store_true",
                help="after training, merge the best checkpoint and run evaluation/run_eval.py "
                "(asks for HF token + LLM key BEFORE training starts)",
            )
            command.add_argument(
                "--no-evaluate", action="store_true",
                help="skip evaluation even if evaluation.after_training is true (sanity runs)",
            )
            command.add_argument("--resume", help="checkpoint directory or latest pointer")
            command.add_argument(
                "--push-to-hub",
                action="store_true",
                help=(
                    "upload the completed adapter plus allowlisted selected-pair "
                    "JSONL and training logs to the private Hub repo"
                ),
            )
    return parser


def _compare_runs(argv: Sequence[str]) -> int:
    """sarvam-lora compare-runs --run LABEL=OUTPUT_DIR ... --out PNG"""
    from pathlib import Path

    from .tracking import plot_run_comparison

    parser = argparse.ArgumentParser(prog="sarvam-lora compare-runs")
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="LABEL=OUTPUT_DIR (the run's checkpoint.output_dir); repeat per run",
    )
    parser.add_argument("--out", required=True, help="output PNG path")
    args = parser.parse_args(argv)
    runs = {}
    for item in args.run:
        label, _, directory = item.partition("=")
        if not label or not directory:
            print(f"error: --run must be LABEL=OUTPUT_DIR, got {item!r}", file=sys.stderr)
            return 2
        output_dir = Path(directory).expanduser()
        try:
            run_id = json.loads((output_dir / "run_metadata.json").read_text(encoding="utf-8"))[
                "run_id"
            ]
        except (OSError, KeyError, ValueError) as exc:
            print(f"error: cannot read run_metadata.json in {output_dir}: {exc}", file=sys.stderr)
            return 2
        runs[label] = (output_dir, run_id)
    path = plot_run_comparison(runs, args.out)
    print(json.dumps({"comparison_png": str(path), "runs": {k: v[1] for k, v in runs.items()}}))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["compare-runs"]:
        return _compare_runs(argv[1:])
    args = _parser().parse_args(argv)
    try:
        if args.command == "train" and args.push_to_hub and args.dry_run:
            raise ValueError("--push-to-hub cannot be used with --dry-run")
        config = load_config(
            args.config,
            allow_unset_assets=args.command in ("validate", "plot-curves"),
        )
        config = apply_cli_overrides(
            config,
            max_steps=getattr(args, "max_steps", None),
            limit=getattr(args, "limit", None) if args.command != "check-markers" else None,
            resume=getattr(args, "resume", None),
            micro_batch_size=getattr(args, "micro_batch", None),
            gradient_accumulation_steps=getattr(args, "grad_accum", None),
            learning_rate=getattr(args, "learning_rate", None),
            output_dir=getattr(args, "output_dir", None),
        )
        if args.command == "lr-sweep":
            from .diagnostics import lr_sweep

            result = lr_sweep(config, values=args.values, steps=args.steps)
            print(json.dumps(result, indent=2, default=str))
            return 0
        if args.command == "overfit-check":
            from .overfit_check import overfit_check

            result = overfit_check(config, checkpoint=args.checkpoint, limit=args.pairs)
            result.pop("rows", None)
            print(json.dumps(result, indent=2, default=str))
            return 0 if result["pass"] else 1
        if args.command == "evaluate":
            from .evaluation import run_before_after, run_evaluation

            if args.checkpoint == "both":
                result = run_before_after(config)
            else:
                result = run_evaluation(config, checkpoint=args.checkpoint, run_name=args.run_name)
            print(json.dumps(result, indent=2, default=str))
            return 0
        if args.command == "export-merged":
            from .export import export_merged_checkpoint

            result = export_merged_checkpoint(
                config, args.checkpoint, args.out, verify=not args.no_verify
            )
            print(json.dumps(result, indent=2, default=str))
            return 0
        if args.command == "check-markers":
            from .diagnostics import check_markers

            result = check_markers(config, limit=args.limit)
            result.pop("rows", None)
            print(json.dumps(result, indent=2, default=str))
            return 0
        if args.command == "plot-curves":
            from pathlib import Path

            from .tracking import plot_loss_curves

            output_dir = Path(config["checkpoint"]["output_dir"]).expanduser()
            run_id = args.run_id or json.loads(
                (output_dir / "run_metadata.json").read_text(encoding="utf-8")
            )["run_id"]
            path = plot_loss_curves(output_dir, run_id)
            print(json.dumps({"run_id": run_id, "loss_curves_png": str(path) if path else None}))
            return 0 if path else 1
        if args.command == "validate":
            result = write_dataset_audit(config)
            print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
            return 0 if result["error_count"] == 0 else 1
        if args.command == "inspect-sample":
            result = inspect_sample(
                config,
                pair_id=args.pair_id,
                index=args.index,
                count=args.count,
            )
            if args.svg:
                svg_path = str(write_timeline_svg(result, args.svg))
                if isinstance(result, list):
                    result = {"samples": result, "timeline_svg": svg_path}
                else:
                    result["timeline_svg"] = svg_path
            print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
            return 0
        if args.command == "prepare-tokens":
            result = prepare_tokens(config, limit=args.limit)
            print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
            return 0
        if args.command == "train":
            evaluate_after = bool(
                not args.dry_run
                and not getattr(args, "no_evaluate", False)
                and (
                    getattr(args, "evaluate_after", False)
                    or (config.get("evaluation") or {}).get("after_training", False)
                )
            )
            secrets = None
            push_token = None
            if evaluate_after:
                from .evaluation import check_ready, collect_secrets

                # Check and ask now: the evaluation runs unattended hours later.
                check_ready(config)
                secrets = collect_secrets()
            if args.push_to_hub and not args.dry_run:
                from .evaluation import collect_push_token

                push_token = collect_push_token()
            if secrets or push_token:
                from .evaluation import preflight_tokens

                for line in preflight_tokens(config, secrets, push_token):
                    print(f"token check OK: {line}")
            result = train(
                config,
                dry_run=args.dry_run,
                limit=args.limit,
                max_steps=args.max_steps,
                resume=args.resume,
                push_to_hub=args.push_to_hub,
                hub_token=push_token,
            )
            print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
            if evaluate_after:
                from .evaluation import _free_gpu, run_before_after

                _free_gpu()
                section = config.get("evaluation") or {}
                # Base and fine-tuned on the same test IDs (before/after for G2).
                evaluation = run_before_after(
                    config, checkpoint=str(section.get("checkpoint", "best")), secrets=secrets
                )
                print(json.dumps({"evaluation": evaluation}, indent=2, default=str))
                hub_result = result.get("hub_upload") if isinstance(result, dict) else None
                if args.push_to_hub and hub_result:
                    from .hub_upload import upload_evaluation_results

                    pushed = upload_evaluation_results(
                        [evaluation["before_after"], *evaluation["results_tarballs"]],
                        repo_id=hub_result["repo_id"],
                        path_in_repo=hub_result["path_in_repo"],
                        token=push_token,
                    )
                    print(json.dumps({"evaluation_upload": pushed}, indent=2))
            return 0
        raise AssertionError(f"unhandled command {args.command}")
    except (
        ImportError,
        IndexError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        KeyError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
