#!/usr/bin/env bash
# One-time setup on the LOGIN node (needs internet): virtualenv + packages + spaCy models.
#   bash setup.sh            (uses python3.11 / 3.12 / 3.10 / python3, whichever exists first)
#   PYTHON=/path/to/python3.11 bash setup.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p "$HOME/tmp"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
export PIP_NO_CACHE_DIR=1

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in python3.11 python3.12 python3.10 python3; do command -v "$c" >/dev/null && { PY="$c"; break; }; done
fi
"$PY" - <<'EOF'
import sys
v = sys.version_info[:2]
assert (3, 10) <= v <= (3, 12), f"need Python 3.10-3.12, got {sys.version.split()[0]} (set PYTHON=...; try `module load python/3.11`)"
print("python", sys.version.split()[0])
EOF

"$PY" -m venv .venv
source .venv/bin/activate
pip install -q --upgrade pip wheel setuptools
pip install -q "torch>=2.4,<2.10" "torchaudio>=2.4,<2.10"
pip install -q -r requirements.txt
python -m spacy download en_core_web_sm -q
python -m spacy download en_core_web_lg -q

python - <<'EOF'
import torch, moshi, transformers, faster_whisper, spacy
print("torch", torch.__version__, "| CUDA build", torch.version.cuda, "| GPU visible here:", torch.cuda.is_available())
print("moshi", moshi.__version__, "| transformers", transformers.__version__)
from IndicTransToolkit import IndicProcessor  # noqa: F401  (fails here if the wheel did not build)
print("setup OK")
EOF
