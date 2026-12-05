"""Paths, constants, deadlines, JSON helpers and the == SUMMARY == block shared by every job."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# timing convention of fast_suite (calibrated timeline): word time = loop index * 0.08 + 0.0248
SR, FRAME, FRAME_S, OFFSET_S = 24000, 1920, 0.08, 0.0248
TEXT_PAD_IDS = (0, 3)

ROOT = Path(os.environ.get("RL_ROOT", Path(__file__).resolve().parents[1])).expanduser()
VENDOR = ROOT / "vendor"


def scratch() -> Path:
    """Heavy, node-local scratch (rollout dumps, wav cache, merged weights)."""
    p = Path(os.environ.get("RL_SCRATCH") or f"/mnt/localssd/{os.environ.get('USER', 'user')}/rl").expanduser()
    p.mkdir(parents=True, exist_ok=True)
    return p


def add_vendor_path() -> None:
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    from .safety import prepare_write
    path = prepare_write(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def write_json(path, obj) -> None:
    from .safety import prepare_write
    path = prepare_write(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def parse_deadline(value: str | None) -> float | None:
    """Absolute deadline: epoch seconds or ISO-8601. Values without an offset are IST (+05:30), never the
    machine's local zone (the cluster runs in UTC; rl.env times are IST)."""
    from datetime import timedelta, timezone
    if not value:
        return None
    value = value.strip()
    try:
        return float(value)
    except ValueError:
        pass
    v = value.replace(" ", "T", 1)
    if v.endswith(("Z", "z")):                   # Python < 3.11 fromisoformat has no 'Z'
        v = v[:-1] + "+00:00"
    dt = datetime.fromisoformat(v)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone(timedelta(hours=5, minutes=30)))
    return dt.timestamp()


def seconds_left(deadline: float | None) -> float:
    return float("inf") if deadline is None else deadline - time.time()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Summary:
    """Collects PASS/FAIL/INFO lines; printed as the == SUMMARY == block at the end of a job.

    Lines are also appended to a JSON file so a resumed job can re-print earlier results."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else None
        self.lines: list[tuple[str, str, str]] = []
        if self.path and self.path.exists():
            self.lines = [tuple(x) for x in json.loads(self.path.read_text(encoding="utf-8"))]

    def add(self, status: str, name: str, detail: str = "") -> None:
        self.lines = [x for x in self.lines if x[1] != name]
        self.lines.append((status, name, detail))
        line = f"{status}: {name}" + (f" | {detail}" if detail else "")
        print(line, flush=True)
        if self.path:
            write_json(self.path, self.lines)

    def ok(self, name, detail=""):
        self.add("PASS", name, detail)

    def fail(self, name, detail=""):
        self.add("FAIL", name, detail)

    def info(self, name, detail=""):
        self.add("INFO", name, detail)

    @property
    def failed(self) -> bool:
        return any(s == "FAIL" for s, _, _ in self.lines)

    def render(self, title: str) -> str:
        out = ["== SUMMARY ==", f"job: {title}  host: {os.uname().nodename if hasattr(os, 'uname') else ''}  "
               f"time: {time.strftime('%Y-%m-%d %H:%M:%S')}"]
        out += [f"{s}: {n}" + (f" | {d}" if d else "") for s, n, d in self.lines]
        out.append("OVERALL: " + ("FAIL" if self.failed else "PASS"))
        out.append("== END ==")
        return "\n".join(out)
