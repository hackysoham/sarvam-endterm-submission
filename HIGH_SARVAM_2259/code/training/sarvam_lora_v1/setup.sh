#!/usr/bin/env bash
# Shared-GPU environment helper for sarvam-lora-sft.
#
# Usage:
#   bash ./setup.sh install         # on the login node (ssh interiit)
#   source ./setup.sh activate      # on the shared GPU node (ssh interiit-gpu)

__sarvam_lora_setup_error() {
    printf 'setup.sh: error: %s\n' "$*" >&2
}

__sarvam_lora_setup_usage() {
    cat >&2 <<'USAGE'
Usage:
  bash ./setup.sh install
  source ./setup.sh activate

Run install on the login node. Source activate in a Bash shell with a visible
NVIDIA GPU; it prepares scratch and persistent run directories and activates
the shared virtual environment.
USAGE
}

__sarvam_lora_setup_project_dir() {
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P
}

__sarvam_lora_setup_install() {
    set -Eeuo pipefail

    local home="${HOME:-}"
    if [[ -z "$home" ]]; then
        __sarvam_lora_setup_error 'HOME is not set.'
        return 1
    fi
    if ! command -v uv >/dev/null 2>&1; then
        __sarvam_lora_setup_error 'uv was not found; install uv on the login node, then retry.'
        return 1
    fi

    local project_dir
    if ! project_dir="$(__sarvam_lora_setup_project_dir)"; then
        __sarvam_lora_setup_error 'could not locate the project directory.'
        return 1
    fi
    if [[ ! -f "$project_dir/pyproject.toml" ]]; then
        __sarvam_lora_setup_error 'pyproject.toml is missing from the project directory.'
        return 1
    fi

    export TMPDIR="$home/tmp"
    export UV_PROJECT_ENVIRONMENT="$home/venvs/sarvam-lora"
    if ! mkdir -p -- "$TMPDIR" "$(dirname -- "$UV_PROJECT_ENVIRONMENT")"; then
        __sarvam_lora_setup_error 'could not create the home-directory temporary and venv directories.'
        return 1
    fi

    cd -- "$project_dir"
    if [[ -f "$project_dir/uv.lock" ]]; then
        printf 'Installing the locked development environment into %s\n' "$UV_PROJECT_ENVIRONMENT"
        uv sync --locked --group dev
    else
        printf 'No uv.lock found; resolving the pinned dependencies from pyproject.toml into %s\n' "$UV_PROJECT_ENVIRONMENT"
        uv sync --group dev
    fi
}

__sarvam_lora_setup_activate() {
    local home="${HOME:-}"
    local user="${USER:-}"
    if [[ -z "$home" ]]; then
        __sarvam_lora_setup_error 'HOME is not set.'
        return 1
    fi
    if [[ -z "$user" || "$user" == "." || "$user" == ".." || "$user" == *"/"* ]]; then
        __sarvam_lora_setup_error 'USER is missing or invalid; cannot safely construct /mnt/localssd/$USER paths.'
        return 1
    fi

    # Check GPU visibility rather than relying on hostnames or scheduler state.
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        __sarvam_lora_setup_error 'no nvidia-smi is available, so no GPU is visible. Refusing compute setup; connect with ssh interiit-gpu.'
        return 1
    fi
    local gpu_list
    if ! gpu_list="$(nvidia-smi -L 2>/dev/null)" || [[ -z "${gpu_list//[[:space:]]/}" ]]; then
        __sarvam_lora_setup_error 'no NVIDIA GPU is visible in this shell. Refusing compute setup; connect with ssh interiit-gpu.'
        return 1
    fi

    local localssd="/mnt/localssd/$user"
    local venv="$home/venvs/sarvam-lora"
    if [[ ! -d /mnt/localssd ]]; then
        __sarvam_lora_setup_error '/mnt/localssd is not available; refusing to place scratch data on another filesystem.'
        return 1
    fi
    if [[ ! -f "$venv/bin/activate" ]]; then
        __sarvam_lora_setup_error "the shared venv is missing at $venv; run bash ./setup.sh install on the login node first."
        return 1
    fi
    if ! mkdir -p -- \
        "$home/tmp" \
        "$localssd/hf" \
        "$localssd/datasets" \
        "$localssd/cache/mimi_tokens" \
        "$home/lora_runs"; then
        __sarvam_lora_setup_error 'could not create one or more scratch or persistent output directories.'
        return 1
    fi

    # shellcheck source=/dev/null
    if ! source "$venv/bin/activate"; then
        __sarvam_lora_setup_error "could not activate the virtual environment at $venv."
        return 1
    fi

    export UV_PROJECT_ENVIRONMENT="$venv"
    export HF_HOME="$localssd/hf"
    export TMPDIR="$home/tmp"
    printf 'Activated %s; GPU visibility confirmed. Scratch: %s; persistent runs: %s/lora_runs\n' \
        "$venv" "$localssd" "$home"
}

if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    __sarvam_lora_setup_source_entry() {
        local status
        # Source mode is intentionally limited to activate so exports and PATH
        # changes remain in the calling shell.
        if [[ "$#" -ne 1 || "$1" != "activate" ]]; then
            __sarvam_lora_setup_usage
            status=2
        elif __sarvam_lora_setup_activate; then
            status=0
        else
            status=$?
        fi
        unset -f __sarvam_lora_setup_error \
            __sarvam_lora_setup_usage \
            __sarvam_lora_setup_project_dir \
            __sarvam_lora_setup_install \
            __sarvam_lora_setup_activate \
            __sarvam_lora_setup_source_entry
        return "$status"
    }
    __sarvam_lora_setup_source_entry "$@"
    return $?
fi

if [[ "$#" -ne 1 ]]; then
    __sarvam_lora_setup_usage
    exit 2
fi

case "$1" in
    install)
        __sarvam_lora_setup_install
        ;;
    activate)
        __sarvam_lora_setup_error 'activate must be sourced in the GPU shell: source ./setup.sh activate'
        exit 2
        ;;
    *)
        __sarvam_lora_setup_usage
        exit 2
        ;;
esac
