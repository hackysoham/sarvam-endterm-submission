"""README.md / STATUS.md for the results repo (rewritten at every phase from what exists on disk).

  python -m rl.report readme
  python -m rl.report status "<phase>" ["<one-line note>"]
"""
from __future__ import annotations

import json
import subprocess
import sys
import time

from .common import ROOT


def _json(p):
    p = ROOT / p
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip() or "(no git)"
    except Exception:  # noqa: BLE001
        return "(no git)"


def readme() -> str:
    from .provenance import NOT_BIT_REPRODUCIBLE, code_sha
    sw = _json("weights/start/start_weights.json") or {}
    prep = _json("data/prep_report.json") or {}
    p1 = _json("tests/P1.json") or {}
    lines = [
        "# sarvam-s2st-rl (private)",
        "",
        "GRPO-style RL stage on **v9_best** (Hibiki-Zero-3B fine-tune; 65_dep40, audio temperature 0.6) for the "
        "Sarvam Hindi->English streaming S2ST problem statement (Inter IIT Tech Meet 15.0).",
        "",
        "**Private on purpose**: holds merged weights of a checkpoint that may not be redistributed.",
        "",
        "RL uses no Bulbul target audio; no rejection-sampling SFT. Rewards use en_text references only "
        "(no MetricX / LLM judges in the loop). Only a new LoRA on the temporal transformer is trained.",
        "",
        "## Start weights",
        f"- recipe: `{json.dumps(sw.get('recipe', {}).get('kind', 'pending'))}`",
        f"- sha256 (`weights/start/model.safetensors`): `{sw.get('sha256', 'pending')}`",
        f"- code: rl_job commit `{commit()}`, code sha256 `{code_sha()[0][:16]}` (logs/provenance_*.json)",
        "",
        "## Reproducibility",
        NOT_BIT_REPRODUCIBLE,
        "",
        "## Phases",
        "| phase | where | status |",
        "|---|---|---|",
        f"| A setup + P1 | `tests/P1.json` | {'PASS' if p1.get('pass') else ('FAIL' if p1 else 'pending')} |",
        f"| B data prep | `data/prep_report.json` | {str(prep.get('rl_clips', 'pending'))} clips |",
        "| C smoke (P2-P5) | `tests/` | pending |",
        "| D probe | `probe/` | pending |",
        "| E-F training | `runs/` | pending |",
        "| G selection | `eval/val/selection/` | pending |",
        "| H final test | `eval/test/` | pending |",
        "",
        "## Before / after (test set, full eval pipeline)",
        "pending",
        "",
        f"_updated {time.strftime('%Y-%m-%d %H:%M:%S')}_",
    ]
    return "\n".join(lines) + "\n"


def status(phase: str, note: str = "") -> str:
    p = ROOT / "STATUS.md"
    old = p.read_text(encoding="utf-8") if p.exists() else "# RL status\n\n| time | phase | note |\n|---|---|---|\n"
    return old + f"| {time.strftime('%Y-%m-%d %H:%M')} | {phase} | {note} |\n"


if __name__ == "__main__":
    if sys.argv[1] == "readme":
        from .safety import check_write
        check_write(ROOT / "README.md").write_text(readme(), encoding="utf-8")
    elif sys.argv[1] == "status":
        from .safety import check_write
        check_write(ROOT / "STATUS.md").write_text(status(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else ""), encoding="utf-8")
