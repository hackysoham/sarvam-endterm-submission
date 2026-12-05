"""Filesystem + disk safety (SPEC amendment "Safety additions" items 2-3).

Write roots: $RL_ROOT, $RL_SCRATCH (= /mnt/localssd/$USER/rl) and the HF cache ($HF_HOME, inside the scratch).
Nothing is written, moved or deleted anywhere else; v9_best's weights, the base checkpoint, the team's Part A copy
and all earlier eval_runs are read-only inputs (they are only ever opened for reading, hard-linked FROM, or
symlinked TO; a hard-linked or symlinked file inside our roots is unlinked first, never written through).

    python -m rl.safety disk --dest DIR [--need-gb N | --like FILE] [--home-copy]
    python -m rl.safety check-path PATH
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path

GB = 1 << 30
MARGIN_GB = float(os.environ.get("DISK_MARGIN_GB", "5"))
MAX_HOME_WEIGHT_COPIES = 2
WEIGHT_MIN_BYTES = 1 << 30          # a *.safetensors >= 1 GB under $RL_ROOT counts as a merged-weight copy


class UnsafeWrite(SystemExit):
    pass


class DiskGuard(SystemExit):
    pass


def _home() -> Path:
    return Path(os.environ.get("HOME") or Path.home()).expanduser()


def write_roots() -> list[Path]:
    roots = []
    for var in ("RL_ROOT", "RL_SCRATCH", "HF_HOME"):
        v = os.environ.get(var)
        if v:
            roots.append(Path(v).expanduser().resolve())
    if not roots:
        raise UnsafeWrite("RL_ROOT / RL_SCRATCH not set: refusing to write (source scripts/env.sh)")
    return roots


def _under(p: Path, roots) -> bool:
    for r in roots:
        try:
            p.relative_to(r)
            return True
        except ValueError:
            pass
    return False


def check_write(path) -> Path:
    """Resolve PATH (following symlinks: writing through a link to a team file is refused) and require it to
    lie under a write root. Returns the absolute path."""
    p = Path(path).expanduser()
    target = p.resolve()
    if not _under(target, write_roots()):
        raise UnsafeWrite(f"REFUSED: write outside the RL roots: {p} -> {target} (allowed: {write_roots()})")
    return p.absolute()


def check_remove(path) -> Path:
    """Removing a link inside our roots is fine even if it points outside: judge the link's own location."""
    p = Path(path).expanduser()
    loc = p.parent.resolve() / p.name
    if not _under(loc, write_roots()):
        raise UnsafeWrite(f"REFUSED: remove outside the RL roots: {p}")
    return loc


def prepare_write(path) -> Path:
    """check_write + break hard links / symlinks before writing, so the shared inode (a read-only input such
    as v9_best's weights or a team audio file) is never truncated."""
    p = Path(path).expanduser()
    if p.is_symlink() or (p.exists() and p.stat().st_nlink > 1):
        check_remove(p).unlink()          # drop our link; the linked input itself is untouched
    p = check_write(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


# ------------------------------------------------------------------ disk
def _quota_free_bytes(path: Path) -> int | None:
    """Free bytes under the user's quota on PATH's filesystem, if `quota` reports one (1 K blocks)."""
    if not shutil.which("quota"):
        return None
    try:
        r = subprocess.run(["quota", "-w", "-p"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    best = None
    for line in r.stdout.splitlines():
        t = line.split()
        if len(t) >= 4 and re.fullmatch(r"\d+\*?", t[1]) and t[2].isdigit() and t[3].isdigit():
            used, soft, hard = int(t[1].rstrip("*")), int(t[2]), int(t[3])
            limit = soft or hard
            if limit:
                free = (limit - used) * 1024
                best = free if best is None else min(best, free)
    return best


def free_bytes(path) -> int:
    p = Path(path).expanduser()
    while not p.exists():
        p = p.parent
    free = shutil.disk_usage(p).free
    if _under(p.resolve(), [_home().resolve()]):
        q = _quota_free_bytes(p)
        if q is not None:
            free = min(free, q)
    return free


def home_weight_copies(exclude=None) -> list[Path]:
    """Merged-weight copies we keep in $HOME: *.safetensors >= 1 GB under $RL_ROOT (hard links counted once)."""
    root = Path(os.environ.get("RL_ROOT", _home() / "rl_job")).expanduser().resolve()
    if not _under(root, [_home().resolve()]):
        return []
    seen, out = set(), []
    ex = Path(exclude).resolve() if exclude else None
    for f in root.rglob("*.safetensors*"):
        try:
            st = f.stat()
        except OSError:
            continue
        if st.st_size < WEIGHT_MIN_BYTES or (st.st_dev, st.st_ino) in seen or (ex and f.resolve() == ex):
            continue
        seen.add((st.st_dev, st.st_ino))
        out.append(f)
    return out


def disk_guard(dest, need_bytes: int, home_copy: bool = False, label: str = "write") -> None:
    """Stop with a clear message (DiskGuard, exit 1) instead of filling the quota.
    - free space at DEST (quota-aware in $HOME) must exceed need + MARGIN_GB
    - home_copy: DEST will hold a merged-weight copy in $HOME; at most MAX_HOME_WEIGHT_COPIES may exist after it
    - always also reports $HOME and the SSD so a full home is caught early."""
    dest = Path(dest).expanduser()
    free = free_bytes(dest)
    need = need_bytes + MARGIN_GB * GB
    if free < need:
        raise DiskGuard(f"DISK GUARD: {label}: {dest} has {free / GB:.1f} GB free, needs {need_bytes / GB:.1f} GB "
                        f"+ {MARGIN_GB:.0f} GB margin. Free space (delete old runs under $RL_SCRATCH or "
                        f"$RL_ROOT/runs) and re-run; nothing was written.")
    if home_copy:
        existing = home_weight_copies(exclude=dest if dest.suffix else None)
        if len(existing) + 1 > MAX_HOME_WEIGHT_COPIES:
            raise DiskGuard(f"DISK GUARD: {label}: {len(existing)} merged-weight copies already in $HOME "
                            f"({', '.join(map(str, existing))}); the limit is {MAX_HOME_WEIGHT_COPIES}. "
                            "Keep the extra copy on the SSD instead; nothing was written.")


def disk_report() -> str:
    parts = [f"home {free_bytes(_home()) / GB:.0f} GB free"]
    s = os.environ.get("RL_SCRATCH")
    if s:
        parts.append(f"ssd {free_bytes(s) / GB:.0f} GB free")
    parts.append(f"weight copies in home {len(home_weight_copies())}/{MAX_HOME_WEIGHT_COPIES}")
    return ", ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("disk")
    d.add_argument("--dest", required=True)
    d.add_argument("--need-gb", type=float, default=0.0)
    d.add_argument("--like", help="need the size of this file")
    d.add_argument("--home-copy", action="store_true")
    d.add_argument("--label", default="write")
    c = sub.add_parser("check-path")
    c.add_argument("path")
    sub.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "disk":
        need = int(a.need_gb * GB)
        if a.like:
            need = max(need, Path(a.like).stat().st_size)
        disk_guard(a.dest, need, a.home_copy, a.label)
        print(f"disk OK for {a.label}: {disk_report()}")
    elif a.cmd == "check-path":
        print(check_write(a.path))
    else:
        print(disk_report())


if __name__ == "__main__":
    main()
