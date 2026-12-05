"""CLI entrypoint for 12-domain synthetic text generation."""
from __future__ import annotations

import argparse
import getpass
import os
import sys

from .engine.runner import generate_corpus


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="meeseks-text",
        description="Mr. Meeseks - 12-Domain Synthetic Hindi Text Generator (IndicVoices Level 1)",
    )
    parser.add_argument("--samples", type=int, default=10800, help="Number of samples to generate (default: 10,800 ~ 80+ hours with 60/40 dual duration split)")
    parser.add_argument("--workers", type=int, default=8, help="Number of concurrent generation threads")
    parser.add_argument("--out", default="data/sentences.jsonl", help="Output JSONL filepath")
    parser.add_argument("--model", default="qwen/qwen-2.5-72b-instruct", help="LLM model (e.g. qwen/qwen-2.5-72b-instruct:free)")
    parser.add_argument("--base-url", default="https://openrouter.ai/api/v1", help="OpenAI-compatible API base URL")
    parser.add_argument("--api-key", help="API key(s), comma-separated for multi-key pool (or set OPENROUTER_API_KEY env var)")
    parser.add_argument("--strict-llm", action="store_true", help="Strictly enforce 100%% LLM generation (waits on rate limits, disables fallback templates)")

    args = parser.parse_args(argv)

    api_key = args.api_key or os.getenv("OPENROUTER_API_KEY") or os.getenv("GROQ_API_KEY")
    if not api_key and sys.stdin.isatty():
        try:
            val = getpass.getpass("Enter API key (press Enter to run with audited fallbacks): ").strip()
            if val:
                api_key = val
        except Exception:
            pass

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


if __name__ == "__main__":
    sys.exit(main())
