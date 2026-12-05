#!/usr/bin/env bash
# Build checkpoint + model folder for dep040 at audio temp 0.6 (no new merge: reuses dep040's merged weights) and verify.
set -euo pipefail
SSD=/mnt/localssd/$USER; V=$SSD/lora_runs/sarvam_v7/v9_full
C=$V/checkpoints/v9s1500_xdep040ta060; M=$V/eval_models/v9s1500_xdep040ta060
mkdir -p $C $M
ln -sfn $V/checkpoints/v9s1500_pt_dep040/adapter.safetensors $C/adapter.safetensors
cp $V/checkpoints/v9s1500_pt_dep040/SCALED_FROM.json $C/SCALED_FROM.json
echo '{"temp": 0.6}' > $C/LM_GEN_OVERRIDE.json
ln -sfn $V/eval_models/v9s1500_pt_dep040/model.safetensors $M/model.safetensors
cd ~/sarvam_v7/lora_finetuning; sed -i 's/\r$//' src/sarvam_lora_sft/evaluation.py
export PATH="$HOME/.local/bin:$PATH"; source ./setup.sh activate >/dev/null
uv run --no-sync --env-file .env.run python - <<'P'
import json, os
from pathlib import Path
from sarvam_lora_sft.config import load_config
from sarvam_lora_sft.evaluation import prepare_model_folder
c = load_config("configs/variants/v9_eval.yaml")
ck = f"/mnt/localssd/{os.environ['USER']}/lora_runs/sarvam_v7/v9_full/checkpoints/v9s1500_xdep040ta060"
folder, label = prepare_model_folder(c, ck)
print("folder", folder, label)
print("config lm_gen_config", json.load(open(folder / "config.json"))["lm_gen_config"])
from moshi.models import loaders
d = Path(folder); cfg = json.load(open(d / "config.json"))
info = loaders.CheckpointInfo.from_hf_repo("kyutai/hibiki-zero-3b-pytorch-bf16", str(d / "model.safetensors"),
        str(d / cfg["mimi_name"]), str(d / cfg["tokenizer_name"]), config_path=d / "config.json")
print("moshi CheckpointInfo.lm_gen_config", info.lm_gen_config)
print("weights", os.path.realpath(d / "model.safetensors"))
P
