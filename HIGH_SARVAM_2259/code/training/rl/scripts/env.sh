#!/usr/bin/env bash
# Sourced by every job script: config, secrets, caches on the SSD, Python env, logging helpers.
# shellcheck disable=SC1090,SC1091

RL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$RL_ROOT" || return 1
set -a
. "$RL_ROOT/configs/rl.env"
set +a
RL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # the unpacked job wins over rl.env
export RL_ROOT

# --- secrets: only the two named tokens; nothing implicit may leak in
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN HF_TOKEN_PATH
if [ -f "$HOME/.rl_secrets" ]; then
  if [ "$(stat -c %a "$HOME/.rl_secrets")" != "600" ]; then
    echo "$HOME/.rl_secrets must be mode 600 (chmod 600 $HOME/.rl_secrets)" >&2
    return 1 2>/dev/null || exit 1
  fi
  . "$HOME/.rl_secrets"
fi
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_ENABLE_HF_TRANSFER=0

# --- heavy scratch + caches on the node-local SSD. Write roots (SPEC safety item 2): $RL_ROOT, $RL_SCRATCH
# (= /mnt/localssd/$USER/rl) and the HF cache inside it. Nothing else is ever written, moved or deleted.
export RL_SCRATCH="${RL_SCRATCH:-/mnt/localssd/$USER/rl}"
case "$RL_SCRATCH" in
  "/mnt/localssd/$USER/rl"|"/mnt/localssd/$USER/rl/"*) ;;
  *) echo "RL_SCRATCH must be /mnt/localssd/$USER/rl (got $RL_SCRATCH)" >&2; return 1 2>/dev/null || exit 1 ;;
esac
case "$RL_ROOT" in
  "/mnt/localssd/$USER/"*|"$HOME"/*) ;;      # default: ~/rl_job (shared home); /mnt/localssd also allowed
  *) echo "RL_ROOT must be under /mnt/localssd/$USER or \$HOME (got $RL_ROOT)" >&2; return 1 2>/dev/null || exit 1 ;;
esac
mkdir -p "$RL_SCRATCH"/{tmp,hf,torch,triton,inductor,pycache,xdg,mpl,cuda,wandb} "$RL_ROOT/logs" 2>/dev/null || true
export TMPDIR="$RL_SCRATCH/tmp" HF_HOME="$RL_SCRATCH/hf" TORCH_HOME="$RL_SCRATCH/torch" \
  TRITON_CACHE_DIR="$RL_SCRATCH/triton" TORCHINDUCTOR_CACHE_DIR="$RL_SCRATCH/inductor" \
  PYTHONPYCACHEPREFIX="$RL_SCRATCH/pycache" XDG_CACHE_HOME="$RL_SCRATCH/xdg" MPLCONFIGDIR="$RL_SCRATCH/mpl" \
  CUDA_CACHE_PATH="$RL_SCRATCH/cuda" WANDB_DIR="$RL_SCRATCH/wandb" WANDB_MODE=offline \
  PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

# --- python: VENV from rl.env, else the one setup_env.sh picked
if [ -z "${VENV:-}" ] && [ -f "$RL_ROOT/configs/venv.txt" ]; then
  VENV="$(cat "$RL_ROOT/configs/venv.txt")"
fi
export VENV
PY="${VENV:+$VENV/bin/python}"
PY="${PY:-python3}"
export PY
export PYTHONPATH="$RL_ROOT:$RL_ROOT/vendor:$RL_ROOT/.pydeps${PYTHONPATH:+:$PYTHONPATH}"

# --- logging helpers
start_log() {   # start_log <job>: tee everything to logs/<job>_<time>.log
  RL_JOB="$1"
  RL_LOG="$RL_ROOT/logs/${1}_$(date +%Y%m%d_%H%M%S).log"
  export RL_JOB RL_LOG
  exec > >(tee -a "$RL_LOG") 2>&1
  echo "[$(date +%T)] === $1 start on $(hostname) (log $RL_LOG)"
  "$PY" -m rl.provenance "$1" || echo "provenance not written (see above)"
}
say() { echo "[$(date +%T)] $*"; }
summary_file() { echo "$RL_ROOT/logs/${1}_summary.json"; }
mark() { "$PY" -c 'import sys; from rl.common import Summary; Summary(sys.argv[1]).add(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "")' "$(summary_file "$RL_JOB")" "$@"; }
print_summary() { "$PY" -c 'import sys; from rl.common import Summary; print(Summary(sys.argv[1]).render(sys.argv[2]))' "$(summary_file "$RL_JOB")" "$RL_JOB"; }
deadline_ok() {  # deadline_ok "<ISO time>": true while now < deadline; no offset given -> IST (cluster runs UTC)
  [ -z "${1:-}" ] && return 0
  local d="$1"
  case "$d" in *+[0-9][0-9]:[0-9][0-9]|*Z) ;; *) d="$d+05:30" ;; esac
  [ "$(date +%s)" -lt "$(date -d "${d/ /T}" +%s)" ]
}
repo_guard() {   # RL_FINAL_EVAL §2: every script that touches the results repo calls this first
  local out
  if out="$("$PY" -m rl.hub ensure-private 2>&1)" && echo "$out" | grep -q "private=True"; then
    mark PASS repo "$RESULTS_REPO private=True"
    echo "repo: $RESULTS_REPO private=True"
  else
    echo "$out" | sed 's/hf_[A-Za-z0-9]*/hf_***/g' | tail -n 3
    mark FAIL repo "results repo is public or unverifiable: nothing uploaded"
    print_summary
    exit 2
  fi
}
in_roots() {   # in_roots PATH...: refuse (exit 3) any write/move/delete target outside $RL_ROOT / $RL_SCRATCH
  local p r
  for p in "$@"; do
    r="$(realpath -m -- "$p")"
    case "$r" in
      "$(realpath -m -- "$RL_ROOT")"|"$(realpath -m -- "$RL_ROOT")"/*|"$(realpath -m -- "$RL_SCRATCH")"|"$(realpath -m -- "$RL_SCRATCH")"/*) ;;
      *) echo "REFUSED: write outside the RL roots: $p ($r)" >&2; exit 3 ;;
    esac
  done
}
disk_guard() {   # disk_guard DEST LIKE_FILE LABEL [--home-copy]: stop before filling home quota / SSD
  "$PY" -m rl.safety disk --dest "$1" --like "$2" --label "$3" ${4:+"$4"} || { mark FAIL disk "$3: see message above"; print_summary; exit 4; }
}
