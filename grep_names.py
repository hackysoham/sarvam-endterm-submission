#!/usr/bin/env python3
"""Grep a tree for names/handles/emails that could map to a person.

Default target: HIGH_SARVAM_2259/
Default skips: .git, __pycache__, .DS_Store, binaries, files >5 MB,
               and code/training_logs (use --include-logs to scan logs).

Examples:
  python3 grep_names.py
  python3 grep_names.py --include-logs
  python3 grep_names.py --include-large --include-team
  python3 grep_names.py --json
  python3 grep_names.py --fail-on-hit
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

CATEGORIES = {
    "personal": [
        r"namang",
        r"hackysoham",
        r"cshravan",
        r"yuvrajkc",
        r"kc-yuvraj",
        r"divyanis525-lang",
        r"dhanavignesh",
        r"soham",
        r"sohamlabhshetwar",
        r"manas",
        r"manasagrawal",
        r"sagnik",
        r"acriticalcynic",
        r"shravan",
        r"lakshya",
        r"p1x3lph4nt0m",
        r"146511679",
        r"saurabh",
        r"saurabh-sah",
        r"saurabhiitbhu",
        r"saura(?![a-z])",
    ],
    "organiser": [
        r"dhruvsarvam",
    ],
    "upstream": [
        r"harveenchadha",
    ],
    "team": [
        r"team2259",
        r"2-2-59",
    ],
}

SKIP_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "node_modules",
    ".mypy_cache", ".pytest_cache", ".ruff_cache",
}
SKIP_EXTS = {
    ".pyc", ".pyo", ".so", ".dylib", ".png", ".jpg", ".jpeg", ".gif",
    ".webp", ".pdf", ".zip", ".gz", ".tar", ".wav", ".mp3", ".flac",
    ".m4a", ".mp4", ".mov", ".safetensors", ".pt", ".bin", ".lock",
    ".db", ".sqlite", ".DS_Store",
}


def is_text(path: str, max_size: int) -> bool:
    try:
        if os.path.getsize(path) > max_size:
            return False
        with open(path, "rb") as f:
            chunk = f.read(4096)
        return b"\x00" not in chunk
    except OSError:
        return False


def build_patterns(include_team: bool, extra: list[str]):
    pats = []
    for cat, items in CATEGORIES.items():
        if cat == "team" and not include_team:
            continue
        for item in items:
            pats.append((cat, item, re.compile(item, re.IGNORECASE)))
    for item in extra:
        pats.append(("extra", item, re.compile(item, re.IGNORECASE)))
    return pats


def scan_tree(root: str, pats, include_logs: bool, include_large: bool,
              max_size: int, max_hits: int):
    hits = []
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d not in SKIP_DIRS]
        if not include_logs and "training_logs" in dp.split(os.sep):
            dn[:] = []
            continue
        for f in fn:
            if f == ".DS_Store":
                continue
            p = os.path.join(dp, f)
            if os.path.splitext(f)[1].lower() in SKIP_EXTS:
                continue
            if not is_text(p, 10**18 if include_large else max_size):
                continue
            try:
                with open(p, encoding="utf-8", errors="ignore") as fh:
                    for lineno, line in enumerate(fh, 1):
                        for cat, pat, rx in pats:
                            if rx.search(line):
                                hits.append({
                                    "category": cat,
                                    "pattern": pat,
                                    "path": p,
                                    "line": lineno,
                                    "text": line.strip()[:300],
                                })
                                if len(hits) >= max_hits:
                                    return hits
            except OSError:
                continue
    return hits


def scan_git(root: str, pats):
    try:
        toplevel = subprocess.check_output(
            ["git", "-C", root, "rev-parse", "--show-toplevel"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        out = subprocess.check_output(
            ["git", "-C", toplevel, "log", "--all", "--format=%an|%ae|%cn|%ce"],
            text=True, stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []
    hits = []
    for line in sorted(set(out.splitlines())):
        for cat, pat, rx in pats:
            if rx.search(line):
                hits.append({"category": "git-" + cat, "pattern": pat,
                             "path": os.path.join(toplevel, ".git"),
                             "line": 0, "text": line})
    return hits


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default="HIGH_SARVAM_2259")
    ap.add_argument("--include-logs", action="store_true",
                    help="scan code/training_logs too (noisy)")
    ap.add_argument("--include-large", action="store_true",
                    help="scan files larger than 5 MB (manifests)")
    ap.add_argument("--include-team", action="store_true",
                    help="include team2259 / 2-2-59 patterns")
    ap.add_argument("--max-size", type=int, default=5_000_000)
    ap.add_argument("--max-hits", type=int, default=5000)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--fail-on-hit", action="store_true")
    ap.add_argument("--pattern", action="append", default=[],
                    help="extra regex (repeatable)")
    args = ap.parse_args()

    pats = build_patterns(args.include_team, args.pattern)
    hits = scan_tree(args.root, pats, args.include_logs, args.include_large,
                     args.max_size, args.max_hits)
    hits += scan_git(args.root, pats)

    if args.json:
        print(json.dumps(hits, ensure_ascii=False, indent=2))
    else:
        print(f"root: {args.root}")
        print(f"patterns: {', '.join(p for _, p, _ in pats)}")
        print(f"hits: {len(hits)}\n")
        for h in hits:
            loc = f"{h['path']}:{h['line']}" if h["line"] else h["path"]
            print(f"[{h['category']}] {h['pattern']}  {loc}")
            if h["text"]:
                print(f"    {h['text']}")
        print("\nsummary:")
        counts = {}
        for h in hits:
            counts[h["pattern"]] = counts.get(h["pattern"], 0) + 1
        for p in sorted(counts):
            print(f"  {p}: {counts[p]}")

    return 1 if (hits and args.fail_on_hit) else 0


if __name__ == "__main__":
    sys.exit(main())
