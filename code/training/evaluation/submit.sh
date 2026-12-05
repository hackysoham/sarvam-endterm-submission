#!/usr/bin/env bash
printf '%s\n' \
    '[DISABLED] This cluster now uses one persistent shared GPU allocation.' \
    'Do not submit or cancel Slurm jobs. Connect with ssh interiit-gpu,' \
    'start tmux, and run ./run_shared_gpu.sh from this directory.' >&2
exit 2
