#!/usr/bin/env bash
#SBATCH --job-name=s2st_eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out
##SBATCH --partition=<your-gpu-partition>     # remove one '#' and fill in if your cluster needs it
##SBATCH --account=<your-account>

# Submit with ./submit.sh (it asks for the secrets and passes them here through a private file).
# All arguments after job.slurm go straight to run_eval.py.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
if [ -n "${S2ST_SECRETS:-}" ]; then trap 'rm -f "$S2ST_SECRETS"' EXIT; fi

source ./env.sh
echo "host $(hostname)  job ${SLURM_JOB_ID:-local}  start $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python run_eval.py "$@"
echo "end $(date)"
