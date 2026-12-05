"""Run provenance for re-runs (SPEC safety item 5; copied into TRAINING_RL.md).

    python -m rl.provenance JOB      -> logs/provenance_<JOB>.json, one line on stdout

Records seeds, the rl.env settings (no secrets), a content hash of the job code (the "commit": rl/, scripts/,
vendor/, configs/rl.env; plus the git commit if the folder is a git checkout), the shipped zip's sha256 if known,
library / GPU versions and determinism flags.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

from .common import ROOT, write_json

NOT_BIT_REPRODUCIBLE = (
    "RL sampling is not bit-reproducible on GPU: rollouts use multinomial sampling on bf16 CUDA kernels "
    "(non-deterministic reductions, batch-size-dependent kernels, cuBLAS workspace), so the same seeds, configs "
    "and code give statistically equivalent but not identical rollouts, rewards and updates. Re-runs use the "
    "seeds, configs and code hash recorded here.")
SECRET_RE = re.compile(r"TOKEN|SECRET|KEY|PASSWORD", re.I)
CODE_GLOBS = ("rl/*.py", "scripts/*.sh", "vendor/*", "configs/rl.env")


def code_sha(root: Path = ROOT) -> tuple[str, int]:
    h = hashlib.sha256()
    files = sorted({p for g in CODE_GLOBS for p in root.glob(g) if p.is_file()})
    for p in files:
        h.update(p.relative_to(root).as_posix().encode() + b"\0")
        h.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest(), len(files)


def rl_env(root: Path = ROOT) -> dict:
    out = {}
    f = root / "configs/rl.env"
    if f.is_file():
        for line in f.read_text(encoding="utf-8").splitlines():
            m = re.match(r"\s*([A-Z_][A-Z0-9_]*)=", line)
            if m and not SECRET_RE.search(m[1]):
                out[m[1]] = os.environ.get(m[1], line.split("=", 1)[1].split("#")[0].strip().strip('"'))
    return out


def _git(root: Path):
    try:
        r = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def collect(job: str, extra: dict | None = None) -> dict:
    sha, n = code_sha()
    d = {"job": job, "time": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "host": platform.node(),
         "code_sha256": sha, "code_files": n, "git_commit": _git(ROOT),
         "zip_sha256": os.environ.get("RL_ZIP_SHA256"),
         "seeds": {"SEED": os.environ.get("SEED"), **{k: v for k, v in os.environ.items() if k.endswith("_SEED")}},
         "rl_env": rl_env(), "python": sys.version.split()[0], "reproducibility": NOT_BIT_REPRODUCIBLE}
    try:
        import torch
        d["torch"] = torch.__version__
        d["cuda"] = torch.version.cuda
        d["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        d["deterministic_algorithms"] = torch.are_deterministic_algorithms_enabled()
        d["cudnn_deterministic"] = torch.backends.cudnn.deterministic
    except Exception:  # noqa: BLE001
        pass
    for mod in ("moshi", "huggingface_hub", "safetensors"):
        try:
            d[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            pass
    if extra:
        d.update(extra)
    return d


def write(job: str, extra: dict | None = None) -> Path:
    d = collect(job, extra)
    text = json.dumps(d)
    if re.search(r"hf_[A-Za-z0-9]{30,}", text):
        raise SystemExit("provenance would contain a token: not written")
    out = ROOT / "logs" / f"provenance_{job}.json"
    write_json(out, d)
    return out


def main():
    job = sys.argv[1] if len(sys.argv) > 1 else "manual"
    p = write(job)
    d = json.loads(p.read_text(encoding="utf-8"))
    print(f"provenance {p.name}: code {d['code_sha256'][:12]} ({d['code_files']} files), seed {d['seeds'].get('SEED')}, "
          f"torch {d.get('torch')}, moshi {d.get('moshi')}, gpu {d.get('gpu')}")


if __name__ == "__main__":
    main()
