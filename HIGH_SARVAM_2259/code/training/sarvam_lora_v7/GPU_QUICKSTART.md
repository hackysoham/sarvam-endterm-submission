# GPU-node quickstart

The GPU bundle contains the standalone project and the selected 2,000-pair
manifest, its Part-A reference index, and its provenance summary. It deliberately
does **not** contain credentials, WAV files, or model weights.

## 1. Copy the bundle from Windows

From PowerShell in the project workspace:

```powershell
ssh interiit "mkdir -p ~/saurabh"
scp "C:\Users\saura\Desktop\sarvam-midterm-submission\2259_Sarvam\sarvam_lora_gpu_bundle.zip" interiit:~/saurabh/
```

## 2. Extract and install on the login node

Connect to `ssh interiit`. Use a new extraction directory; the `mkdir` command
will fail safely if that directory already exists.

```bash
mkdir ~/saurabh/sarvam_lora_gpu_20261127
unzip -q ~/saurabh/sarvam_lora_gpu_bundle.zip -d ~/saurabh/sarvam_lora_gpu_20261127
cd ~/saurabh/sarvam_lora_gpu_20261127/lora_finetuning
bash ./setup.sh install

DATA_DIR="$HOME/lora_runs/sarvam_global_lora_r32_v1/data"
mkdir -p "$DATA_DIR"
for name in \
  selected_training_pairs.jsonl \
  selected_training_pairs.part_a_reference.jsonl \
  selected_training_pairs.summary.json
do
  if [[ -e "$DATA_DIR/$name" ]]; then
    printf 'Refusing to overwrite existing %s\n' "$DATA_DIR/$name" >&2
    exit 1
  fi
done
cp runs/data_preparation/selected_training_pairs.jsonl "$DATA_DIR/"
cp runs/data_preparation/selected_training_pairs.part_a_reference.jsonl "$DATA_DIR/"
cp runs/data_preparation/selected_training_pairs.summary.json "$DATA_DIR/"

if [[ -e .env ]]; then
  printf '.env already exists; inspect it and do not overwrite it.\n' >&2
  exit 1
fi
cp .env.example .env
sed -i "s/REPLACE_WITH_LINUX_USER/$USER/g" .env
chmod 600 .env
```

Save a token authorized for the private base checkpoint in the protected
`~/.hf_token` file, following the token instructions in `README.md`. Never put
tokens in `.env`, this bundle, or a command argument. The audio-staging tool
prompts separately for the Hindi and English dataset read tokens without
echoing or saving them.

## 3. Join the persistent GPU node

Connect with `ssh interiit-gpu`, then:

```bash
cd ~/saurabh/sarvam_lora_gpu_20261127/lora_finetuning
source ./setup.sh activate
tmux new -s sarvam-lora-final
nvidia-smi -L
uv run --env-file .env python -c \
  "import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
```

Keep long downloads and compute inside tmux. Do not start or cancel Slurm jobs.
Coordinate before running: this is one shared H100, 8 CPUs, and 64 GB RAM.
Training checkpoints and final reports are under persistent `/home`; audio and
token cache use `/mnt/localssd/$USER` and must not be the only copy of anything
important.

If only SSH disconnects, reconnect and attach to the existing tmux; do not
start a second training process:

```bash
ssh interiit-gpu
tmux attach -t sarvam-lora-final
```

If the training process stopped, its latest atomic checkpoint is under
`$HOME/lora_runs/sarvam_global_lora_r32_v1/checkpoints/latest.txt`. After
confirming the staged audio, model assets, and full token cache are available,
resume inside tmux with:

```bash
uv run --env-file .env sarvam-lora train \
  --config configs/sarvam_lora_r32.yaml \
  --resume "$HOME/lora_runs/sarvam_global_lora_r32_v1/checkpoints/latest.txt" \
  --push-to-hub
```

Checkpoints include adapter, optimizer/scheduler, RNG, and sampler position,
and are saved every 50 steps. A crash can lose work since the last checkpoint;
resume validation refuses changed manifests, assets, or batch plans. If the GPU
node restarted, `/mnt/localssd/$USER` was wiped: restage audio, re-download
pinned assets, and rerun full token preparation before resuming. `/home`
checkpoints and logs persist. Retried steps are deduplicated in
`training_run.jsonl`; the raw `logs/train.jsonl` remains an append-only history.

## 4. Stage the selected WAVs and validate

The downloader fetches only the 2,000 selected Hindi/English pairs at their
pinned dataset revisions. Run it inside tmux; enter the two authorized dataset
tokens at the hidden prompts:

```bash
uv run --locked sarvam-lora-stage-audio \
  --manifest "$HOME/lora_runs/sarvam_global_lora_r32_v1/data/selected_training_pairs.jsonl" \
  --part-a-root "/mnt/localssd/$USER/datasets/part_a" \
  --part-b-root "/mnt/localssd/$USER/datasets/part_b" \
  --report "$HOME/lora_runs/sarvam_global_lora_r32_v1/data/audio_stage_report.json"
```

Download the pinned model assets as documented in `README.md`, then validate:

```bash
uv run --env-file .env sarvam-lora validate --config configs/sarvam_lora_r32.yaml
uv run --env-file .env sarvam-lora inspect-sample --config configs/sarvam_lora_r32.yaml --index 0 --count 10
uv run --env-file .env sarvam-lora prepare-tokens --config configs/sarvam_lora_r32.yaml --limit 4
uv run --env-file .env sarvam-lora train --config configs/sarvam_lora_r32.yaml --dry-run --limit 4
uv run --env-file .env sarvam-lora train --config configs/sarvam_lora_r32.yaml --limit 4 --max-steps 20
```

Proceed only if validation, inspection, dry-run, and the small overfit test
pass. Then prepare all tokens (and augmented variants) and run one pass
(ceil(train_pairs / 8) steps, see README);
the final command opts in to uploading the adapter and allowlisted training
artifacts to the configured private repo:

```bash
uv run --env-file .env sarvam-lora prepare-tokens --config configs/sarvam_lora_r32.yaml
uv run --env-file .env sarvam-lora train --config configs/sarvam_lora_r32.yaml --push-to-hub
```

The Hub commit is refused unless the repo is confirmed private, the write token
is authorized, and the step destination is unused. It uploads the selected
JSONL, selection summary, per-step log, and coverage metadata alongside the
adapter; it never uploads WAVs, base weights, optimizer state, token cache, or
`.env`. No real GPU run has been performed yet.
