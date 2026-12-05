#!/usr/bin/env bash
# Shared-H100 setup for the standalone Sarvam MFA alignment package.
#
# Usage:
#   bash ./setup.sh install       # login node (ssh interiit)
#   source ./setup.sh activate    # GPU node (ssh interiit-gpu)

set -Eeuo pipefail

_err() { printf 'setup.sh: error: %s\n' "$*" >&2; }
_usage() {
    cat >&2 <<'USAGE'
Usage:
  bash ./setup.sh install
  source ./setup.sh activate

Run install on the login node. Source activate in a compute shell on
ssh interiit-gpu. MFA is CPU-bound; do not run alignment on the login node.
USAGE
}
_project_dir() { cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P; }

_install() {
    local home="${HOME:-}"
    [[ -n "$home" ]] || { _err 'HOME is not set.'; return 1; }
    command -v uv >/dev/null 2>&1 || {
        _err 'uv was not found; install uv on the login node first.'
        return 1
    }

    local project
    project="$(_project_dir)"
    [[ -f "$project/pyproject.toml" ]] || {
        _err 'pyproject.toml is missing.'
        return 1
    }

    export TMPDIR="$home/tmp"
    export UV_PROJECT_ENVIRONMENT="$home/venvs/mfa-align"
    mkdir -p "$TMPDIR" "$(dirname "$UV_PROJECT_ENVIRONMENT")"
    cd "$project"

    printf 'Installing the Python orchestrator into %s\n' "$UV_PROJECT_ENVIRONMENT"
    uv sync --locked

    local mfa_env="${MFA_ENV:-$home/venvs/mfa}"
    local micromamba="${MICROMAMBA:-$home/.local/bin/micromamba}"
    if [[ ! -x "$mfa_env/bin/mfa" ]]; then
        if [[ ! -x "$micromamba" ]]; then
            printf 'Installing micromamba at %s\n' "$micromamba"
            mkdir -p "$home/.local/bin"
            curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest \
                | tar -xj -C "$home/.local" bin/micromamba
        fi
        export MAMBA_ROOT_PREFIX="$home/.micromamba"
        printf 'Creating MFA environment at %s\n' "$mfa_env"
        "$micromamba" create -y -p "$mfa_env" -c conda-forge \
            montreal-forced-aligner ffmpeg
    fi
    [[ -x "$mfa_env/bin/mfa" ]] || {
        _err "MFA installation did not produce $mfa_env/bin/mfa"
        return 1
    }
    printf 'Installed. MFA environment: %s\n' "$mfa_env"
}

_activate() {
    local home="${HOME:-}"
    local user="${USER:-}"
    [[ -n "$home" && -n "$user" ]] || { _err 'HOME/USER is not set.'; return 1; }

    local project venv mfa_env
    project="$(_project_dir)"
    venv="$home/venvs/mfa-align"
    mfa_env="${MFA_ENV:-$home/venvs/mfa}"
    [[ -f "$venv/bin/activate" ]] || {
        _err "missing $venv; run bash ./setup.sh install on ssh interiit first."
        return 1
    }
    [[ -x "$mfa_env/bin/mfa" ]] || {
        _err "missing $mfa_env/bin/mfa; run bash ./setup.sh install on ssh interiit first."
        return 1
    }
    local scratch_root
    if [[ -d /mnt/localssd ]]; then
        scratch_root="/mnt/localssd/$user"
    else
        scratch_root="$home"
    fi

    # shellcheck source=/dev/null
    source "$venv/bin/activate"
    export UV_PROJECT_ENVIRONMENT="$venv"
    export MFA_ENV="$mfa_env"
    export MFA_ROOT_DIR="${MFA_ROOT_DIR:-$home/.mfa}"
    export MFA_WORK_DIR="${MFA_WORK_DIR:-$scratch_root/mfa_work}"
    export MFA_OUTPUT_DIR="${MFA_OUTPUT_DIR:-$home/mfa_runs}"
    export MFA_JOBS="${MFA_JOBS:-4}"
    export HF_HOME="${HF_HOME:-$scratch_root/hf}"
    export TMPDIR="${TMPDIR:-$home/tmp}"
    export PATH="$mfa_env/bin:$venv/bin:$PATH"
    mkdir -p "$MFA_ROOT_DIR" "$MFA_WORK_DIR" "$MFA_OUTPUT_DIR" "$TMPDIR" "$HF_HOME"
    printf 'Activated %s\nMFA=%s\nwork=%s\noutput=%s\n' \
        "$venv" "$mfa_env" "$MFA_WORK_DIR" "$MFA_OUTPUT_DIR"
    printf 'MFA is CPU-bound; start with --jobs %s and do not use logical threads.\n' \
        "$MFA_JOBS"
}

if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    if [[ "$#" -ne 1 || "$1" != "activate" ]]; then
        _usage
        return 2
    fi
    _activate
    return $?
fi

if [[ "$#" -ne 1 ]]; then
    _usage
    exit 2
fi
case "$1" in
    install) _install ;;
    activate) _err 'activate must be sourced: source ./setup.sh activate'; exit 2 ;;
    *) _usage; exit 2 ;;
esac
