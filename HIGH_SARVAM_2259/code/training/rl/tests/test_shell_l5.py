"""L5: every .sh parses (bash -n), passes shellcheck (when available), uses LF endings and strict mode."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((ROOT / "scripts").glob("*.sh")) + sorted((ROOT / "vendor").glob("*.sh"))
TEXT = [p for p in ROOT.rglob("*") if p.is_file() and p.suffix in (".sh", ".py", ".env", ".md")
        and ".pydeps" not in p.parts and "__pycache__" not in p.parts]


def _usable_bash():
    """Return a bash that actually runs (skip the Windows WSL stub)."""
    bash = shutil.which("bash")
    if not bash:
        return None
    try:
        probe = subprocess.run([bash, "-c", "echo ok"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return bash if probe.returncode == 0 and "ok" in (probe.stdout or "") else None


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_bash_n(path):
    bash = _usable_bash()
    if not bash:
        pytest.skip("no usable bash")
    r = subprocess.run([bash, "-n", str(path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_shellcheck(path):
    import os
    sc = os.environ.get("SHELLCHECK") or shutil.which("shellcheck")
    if not sc:
        pytest.skip("no shellcheck")
    r = subprocess.run([sc, "-x", "-S", "warning", "-e", "SC1090,SC1091,SC2034", str(path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("path", TEXT, ids=lambda p: str(p.relative_to(ROOT)))
def test_lf_endings(path):
    assert b"\r\n" not in path.read_bytes(), f"CRLF in {path}"


@pytest.mark.parametrize("path", [p for p in SCRIPTS if p.parent.name == "scripts"], ids=lambda p: p.name)
def test_strict_mode(path):
    text = path.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash")
    if path.name not in ("env.sh", "status.sh"):
        assert "set -euo pipefail" in text
