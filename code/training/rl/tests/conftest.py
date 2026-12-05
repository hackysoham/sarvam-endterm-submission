import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "vendor"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ.setdefault("USER", "test")          # fast_suite reads $USER at import
os.environ.setdefault("NO_TORCH_COMPILE", "1")  # tiny-model tests on CPU
# write roots for rl.safety: the job folder + the system temp dir (pytest's tmp_path lives there)
import tempfile  # noqa: E402

os.environ.setdefault("RL_ROOT", str(ROOT))
os.environ.setdefault("RL_SCRATCH", str(Path(tempfile.gettempdir()).resolve()))
os.environ.pop("HF_HOME", None)
import rl.common  # noqa: E402,F401  (fix ROOT before any test monkeypatches RL_ROOT)
# tests must not see the live run's v9_best selection (scripts/env.sh exports configs/rl.env)
for _v in ("V9_REPO_FILE", "V9_SOURCE", "V9_BEST_WEIGHTS", "V9_BEST_ADAPTER"):
    os.environ.pop(_v, None)
