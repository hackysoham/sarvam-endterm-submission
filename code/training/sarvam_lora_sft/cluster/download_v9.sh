#!/usr/bin/env bash
# Download Lorav9T/sarvam-hi-en-s2st @ f7c0f198 train + val (Hindi + English WAVs, manifests) to the SSD.
# Resumable: rerun to fetch what is missing. Fast path: cluster/fetch_v9_audio.py (see its docstring). Token: hidden prompt, process memory only.
# Run: ssh -t interiit "cd sarvam_v7/lora_finetuning && srun --jobid=6418 --overlap --pty bash cluster/download_v9.sh"
set -euo pipefail
SSD="/mnt/localssd/$USER"
cd "$HOME/sarvam_v7/lora_finetuning"
read -r -s -p "token that can read Lorav9T/sarvam-hi-en-s2st: " V9_HF_TOKEN; echo
export V9_HF_TOKEN TMPDIR="$SSD/tmp" HF_HOME="$SSD/hf" HF_HUB_ENABLE_HF_TRANSFER=0
mkdir -p "$SSD/datasets/v9_final" "$SSD/tmp"
echo "=== fetch $(date +%T)"
evaluation/.venv/bin/python cluster/fetch_v9_audio.py || echo "=== fetch incomplete: rerun this script to resume"
unset V9_HF_TOKEN
echo "=== DOWNLOAD SCRIPT DONE $(date +%T)"
