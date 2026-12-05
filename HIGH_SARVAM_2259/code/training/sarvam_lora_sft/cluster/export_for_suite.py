"""Merge a LoRA checkpoint into a model folder the fast suite / run_eval can load.
Prints the folder as the last line. Skips the merge if it already exists.
  uv run --no-sync --env-file .env.run python cluster/export_for_suite.py CONFIG CHECKPOINT_DIR"""
import sys

from sarvam_lora_sft.config import load_config
from sarvam_lora_sft.evaluation import prepare_model_folder

config = load_config(sys.argv[1])
folder, desc = prepare_model_folder(config, sys.argv[2])
print(desc, flush=True)
print(folder, flush=True)
