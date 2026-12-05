# Sourced by job.slurm and run_interactive.sh: activates the venv and makes the pip CUDA libraries
# (cuDNN 9 / cuBLAS 12) visible to CTranslate2, which faster-whisper uses.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/.venv/bin/activate"
SITE="$(python -c 'import site; print(site.getsitepackages()[0])')"
export LD_LIBRARY_PATH="$SITE/nvidia/cudnn/lib:$SITE/nvidia/cublas/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
# If your cluster needs it, load modules here, e.g.:  module load cuda/12.4
