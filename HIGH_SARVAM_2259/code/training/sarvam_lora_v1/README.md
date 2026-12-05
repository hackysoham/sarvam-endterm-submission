# Sarvam Hibiki-Zero LoRA fine-tuning

> **Bundle v7 (research-backed settings).** Use `configs/sarvam_lora_v1.yaml`
> (normal Kyutai loss) for run 1, and `configs/sarvam_lora_v1_critical.yaml`
> (custom loss) only if there is time for run 2. Every setting is justified in
> `V1_DECISIONS.md` (kept next to the bundle). Changes from v3:
>
> - Loss = Kyutai's: semantic codebook ×100 (others ×1, normalized), PAD **and**
>   EPAD at 0.5, text + audio 1:1. A test checks it equals moshi-finetune's formula.
> - LoRA rank 64; 16 pairs per step (micro-batch × accumulation); 1 epoch.
> - Kyutai's exact schedule: `OneCycleLR(pct_start=0.05)`; AdamW betas (0.9, 0.95)
>   (OneCycle also cycles beta1 0.95→0.85→0.95, as in Kyutai's training);
>   weight decay 0.1; grad clip 1.0.
> - Augmentation gain range widened to −24..+6 dB.
> - New commands: `lr-sweep`, `check-markers`; `train` accepts
>   `--micro-batch`, `--grad-accum`, `--learning-rate`, `--output-dir`.
> - Still on hold: the team's own validation split (item 17) and the causal
>   filter / English-shift question (item 15).
>
> **v1 data: team split + causal plan (replaces select-pairs / repair / causal filter).**
> English targets are the head-trimmed WAVs from `samplergugu/sarvam-checkpoint-ft-pairs`
> padded with `en_causal_plan.jsonl` (`causal_offset.apply_plan`, before Mimi). Text
> targets are the original `en_text.split()` tokens timed from the plan's `words_out`
> (`causal_offset.token_spans`; first.start / last.end; unmatched tokens interpolated)
> and placed with `frame_placement.py` (`collision_policy: frame_placement`). Only plan
> rows with `status == "ok"` are kept. The plan's numbers are never changed
> (lookahead 1, margin 0.24, max-pause 5, max-tail 6). Hindi EOS (2048) at the real end
> of the Hindi; text EOS right after the padded English; 2-frame tail.
>
> ```sh
> # split manifests: team2-2-59/sarvam_endterm_model@1ad85592 (splits/train.jsonl, splits/val.jsonl)
> uv run sarvam-lora-build-pairs --split-manifest splits/train.jsonl --plan en_causal_plan.jsonl \
>   --split-name train --output "$HOME/sarvam_v1_data/train_pairs.jsonl"
> uv run sarvam-lora-build-pairs --split-manifest splits/val.jsonl --plan en_causal_plan.jsonl \
>   --split-name val --output "$HOME/sarvam_v1_data/val_pairs.jsonl"
> # audio: Hindi from team2-2-59/sarvam-midterm-dataset@d2d8f9e, English from
> # samplergugu/sarvam-checkpoint-ft-pairs@d51f339 (tokens asked at a hidden prompt)
> uv run sarvam-lora-stage-audio --manifest "$HOME/sarvam_v1_data/train_pairs.jsonl" \
>   --part-a-root "$PART_A_AUDIO_ROOT" --part-b-root "$TRAIN_AUDIO_ROOT" --report train_audio_report.json
> # overfit ~20 clips first (spec step 6), then decode them like the server
> uv run --env-file .env sarvam-lora prepare-tokens --config $C --limit 20
> uv run --env-file .env sarvam-lora train --config $C --limit 20 --max-steps 300 --output-dir "$RUN_OUTPUT_DIR/overfit20"
> uv run --env-file .env sarvam-lora overfit-check --config $C --pairs 20 \
>   --checkpoint "$RUN_OUTPUT_DIR/overfit20/checkpoints/latest.txt"
> ```
>
> `overfit-check` passes when every clip emits the text EOS and no first word comes more
> than 0.4 s before the plan's first-word time. `prepare-tokens` skips (does not crash on)
> a pair whose words cannot be placed, records it in `<cache_dir>/skipped_pairs.json`,
> and training leaves it out (listed in `run_metadata.json`).
>
> **v7 order of work on the GPU node (inside tmux):**
>
> ```sh
> C=configs/sarvam_lora_v1.yaml
> # 1. Smoke test on ~10 pairs (include one ~60 s clip) with W&B offline
> uv run --env-file .env sarvam-lora validate --config $C
> uv run --env-file .env sarvam-lora prepare-tokens --config $C --limit 10
> uv run --env-file .env sarvam-lora check-markers --config $C --limit 10
> uv run --env-file .env sarvam-lora train --config $C --limit 10 --max-steps 10 --micro-batch 1 --grad-accum 16 --output-dir "$RUN_OUTPUT_DIR/smoke_mb1"
> uv run --env-file .env sarvam-lora train --config $C --limit 10 --max-steps 10 --micro-batch 4 --grad-accum 4 --output-dir "$RUN_OUTPUT_DIR/smoke_mb4"
> uv run --env-file .env sarvam-lora train --config $C --limit 10 --max-steps 10 --micro-batch 8 --grad-accum 2 --output-dir "$RUN_OUTPUT_DIR/smoke_mb8"
> #    -> pick the fastest micro-batch under ~60 GB (logs/train.jsonl: step_total, peak_allocated)
> # 2. Full data: select pairs, stage audio, prepare all tokens
> uv run --env-file .env sarvam-lora prepare-tokens --config $C
> #    -> set training.max_steps = ceil(train_pairs / 16)
> # 3. Learning-rate test (150 steps each), then put the winner in the config
> uv run --env-file .env sarvam-lora lr-sweep --config $C --values 2e-6 1e-5 3e-5 --steps 150
> # 4. Run 1
> uv run --env-file .env sarvam-lora train --config $C
> # 5. Merge the best checkpoint into one model file for the server
> #    (checkpoints/best_validation.json names the best step)
> uv run --env-file .env sarvam-lora export-merged --config $C \
>   --checkpoint "$RUN_OUTPUT_DIR/v7/checkpoints/step_XXXXXXXX" \
>   --out "$RUN_OUTPUT_DIR/v7/merged/model.safetensors"
> ```
>
> **Evaluation (team s2st_eval pipeline, `evaluation/`, unchanged).** One-time:
> `cd evaluation && bash setup.sh` on the login node. Then on the GPU node in tmux:
>
> ```sh
> # run 1; after the epoch: base AND best scored on the same test IDs, then the
> # adapter, logs, pair manifests and both eval results are pushed to the Hub
> # (asks for the HF token + LLM key first, hidden, kept in memory only)
> uv run --env-file .env sarvam-lora train --config $C --evaluate-after --push-to-hub
> # or later, by hand: before/after on the same test IDs
> uv run --env-file .env sarvam-lora evaluate --config $C --checkpoint both
> ```
>
> **Test IDs.** `evaluation.test_ids` (`$EVAL_TEST_IDS` = `splits/test_real.jsonl`)
> fixes which Part A records are scored (`run_eval.py --test-ids`, first `n_records`
> in file order). Before training and again inside run_eval.py the IDs are checked
> against the train and validation pair manifests; any overlap aborts. Scoring is
> Hindi audio only through the same streaming path as the server (input EOS at the
> real end of the audio); the causal plan, `words_out` and English audio are never
> used at eval time. Run names end with the test-ID hash, and
> `$EVAL_OUT_ROOT/before_after_<hash>.json` holds both `consolidated_results`, the
> ID list, hash and count. Use the test split only for final numbers; lr-sweep and
> checkpoint choice use the validation split.
>
> **Hub push (`--push-to-hub`, private repo only).** `hub.repo_id`
> (`team2-2-59/sarvam_endterm_model`) pushes the best-validation checkpoint (the one
> the after-training eval scores; final step if no validation or if validation never
> beat step 0, recorded in `adapter_config.json` `checkpoint_selection`) under
> `lora_adapters/sarvam_lora_v1/step_XXXXXXXX/`: `adapter.safetensors`,
> `adapter_config.json`, `README.md`, and `training_artifacts/` with
> `training_run.jsonl` (production log), `train.jsonl` (append-only history),
> `run_metadata.json` (asset + pair audio hashes, environment, trainable inventory),
> `training_summary.json` (pair coverage), `training_pairs.jsonl` (+ part A
> reference and summary), `validation_pairs.jsonl`, `validation.jsonl`; with
> `--evaluate-after` also `evaluation/before_after_<hash>.json` and both results
> tarballs. No WAVs, optimizer state or secrets are uploaded.
>
> Results: `$EVAL_OUT_ROOT/<run-name>/` and `$EVAL_OUT_ROOT/<run-name>_results.tar.gz`
> (per_record_results.jsonl, consolidated_results.json, traces/, audio_out/, asr/,
> vad/, l3_scores/); log with the consolidated table in `$EVAL_OUT_ROOT/logs/`.
> The evaluator gets a model folder whose `config.json` points at our weights
> (otherwise run_eval.py would download Kyutai's original Hibiki-Zero).
> `evaluation/run_on_gpu_node.sh` runs it standalone without srun/sbatch
> (the original `run_interactive.sh`/`submit.sh`/`job.slurm` are kept but must not
> be used on this cluster).


This is a standalone, installable package ported from the tested training
implementation in `2259_Sarvam/code/training/`. It runs local manifest
validation, inspection, token preparation, and supervised LoRA training.

**No checkpoint, tokenizer, WAV audio, or credentials are included.** The
separate GPU transfer bundle includes the selected 2,000-pair metadata JSONL
and provenance files, but no audio. Model assets and audio must be supplied
separately; the training pipeline requires model assets explicitly and does not
download them implicitly. See
[`NOTICE.md`](NOTICE.md) for provenance and license obligations.

## Requirements

- Python 3.12 or 3.13
- [uv](https://docs.astral.sh/uv/)
- A supported CUDA GPU for practical training; CPU is useful for tests and
  lightweight inspection, not full-model training
- Locally available base checkpoint, matching JSON config, Mimi checkpoint,
  tokenizer, and approved manifests/audio

## InterIIT GPU workflow (current team instructions)

These instructions follow the latest shared-GPU setup and take precedence
over the older Slurm-based steps in `RUNBOOK.md` and
`sarvam_h100_cluster_command_cheatsheet.md`. The team already has one
persistent GPU job:

For a copy/paste transfer and first-run sequence, see
[`GPU_QUICKSTART.md`](GPU_QUICKSTART.md).

- Use `ssh interiit` for editing, Git and package installation only.
- Use `ssh interiit-gpu` to join the shared GPU node. Run compute directly
  there. Do **not** start or cancel jobs with `sbatch`, `srun`, `salloc`, or
  `scancel`.
- The shared allocation is one H100, 8 CPUs and 64 GB RAM. Coordinate before
  running another large job.
- Use `tmux` for any long validation, download, token preparation or training.
  Disconnecting from SSH ends a shell process unless it is inside tmux.
- `/mnt/localssd/$USER` is fast scratch and is wiped on node restart. The
  project output directory is placed in `/home` by default so checkpoints
  survive a node restart; keep within the 80-90 GB team quota. Put large audio
  and token cache on local SSD, and back up important outputs off-cluster.

### 1. Install the isolated environment on the login node

From the project directory after `ssh interiit`. The virtual environment is
under persistent `/home`; `TMPDIR` avoids the login node's small `/tmp`:

```bash
cd ~/path/to/lora_finetuning
bash ./setup.sh install
```

This creates the isolated environment at `$HOME/venvs/sarvam-lora`, uses
`$HOME/tmp` for temporary files, and runs `uv sync --locked --group dev`.
The training package pins Python 3.12/3.13 and Moshi/Torch dependencies.
Package installation is okay on login; do not run model loading, audio
processing, validation over WAVs, or training there.

Following `RUNBOOK.md`, save the authorized Hub token once in the shared home
directory. This prompt does not echo it:

```bash
read -r -s -p "HF token: " TOKEN
printf '\n'
printf '%s\n' "$TOKEN" > "$HOME/.hf_token"
unset TOKEN
chmod 600 "$HOME/.hf_token"
test -s "$HOME/.hf_token" && stat -c '%a %n' "$HOME/.hf_token"
```

Do not print the token, commit `.hf_token`, or put the token in the project
`.env`. For downloads, export it only into the active process; the uploader
can read the protected file directly.

### 2. Join the persistent GPU node and prepare scratch

```bash
ssh interiit-gpu
cd ~/path/to/lora_finetuning
source ./setup.sh activate
tmux new -s sarvam-lora
```

Activation requires a visible NVIDIA GPU (rather than matching a hostname),
activates the shared venv, and creates Hugging Face, dataset and Mimi-token
scratch directories under `/mnt/localssd/$USER`, plus persistent
`$HOME/lora_runs` and `$HOME/tmp`.
Detach with `Ctrl-b`, then `d`; reconnect with `ssh interiit-gpu` and
`tmux attach -t sarvam-lora`. Do not use Slurm commands for this persistent
allocation.

Verify this shell is on the GPU node and the pinned Torch environment sees
BF16-capable CUDA before doing any model work:

```bash
nvidia-smi -L
uv run --env-file .env python -c \
  "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(0))"
```

### 3. Download pinned model assets to local SSD

Copy `.env.example` to `.env`, replace `REPLACE_WITH_LINUX_USER` with the
cluster username, and keep the file private. The token is stored separately
in `~/.hf_token`; export it silently for the downloads below:

```bash
chmod 600 "$HOME/.hf_token"
export HF_TOKEN="$(< "$HOME/.hf_token")"
uv run --env-file .env python -c \
  "from huggingface_hub import whoami; w=whoami(); print(w['name'], w.get('auth', {}).get('accessToken', {}).get('role'))"
# All four files now live in one private repo (the Kyutai files were copied
# unchanged from kyutai/hibiki-zero-3b-pytorch-bf16@23b3e0b4; SHA-256 match).
uv run --env-file .env hf download \
  team2-2-59/sarvam_endterm_model \
  model.safetensors config.json mimi-pytorch-e351c8d8@125.safetensors \
  tokenizer_spm_48k_multi6_2.model \
  --revision 9098f96b76616e51f2836f04f049cda70e07341f \
  --local-dir "$HF_HOME/sarvam-base-checkpoint"
unset HF_TOKEN HUGGINGFACE_HUB_TOKEN
```

The CLI reads `.env` only when explicitly passed with `uv run --env-file`;
otherwise it uses the process environment. The uploader prefers
`HF_TOKEN`/`HUGGINGFACE_HUB_TOKEN` if set, otherwise it reads the protected
`~/.hf_token` file. Never put credentials in command arguments or logs.

The inspected data revisions and join contract are:

- Hindi source: `team2-2-59/sarvam-midterm-dataset` at
  `40c48b93d7fc6c4387d1b92b0e101ad8647b4459`.
- Corrected English target: `team2-2-59/sarvam-midterm-dataset` at
  `14d40e000520bc1aec1569d766969740a2363118`.
- Join key: the shared `id` in the Hindi manifest and English `_meta` /
  `_meta_alignments` shards. All 40,732 IDs join; `_meta` and
  `_meta_alignments` agree on target file path and duration.
- The selection tool uses `_meta_alignments` word times and cross-checks word
  spellings against `_meta`. It excludes non-success alignments, invalid
  zero-width/out-of-duration word spans, and any English transcript that does
  not exactly match the Hindi record's English translation. At the pinned
  revisions, 14,840 records pass these strict checks.
- The bundled 2,000-pair manifest was additionally tokenizer-audited. Eight
  records with malformed SentencePiece offsets or unrepresentable punctuation
  runs were replaced with the next eligible records; the manifest summary
  records those exclusions under `selection.tokenizer_invalid_candidates`.

The manifest generator is offline: download/stage the metadata shards and
source manifest first, then run it on your workstation or inside tmux on
`interiit-gpu` (not on the login node). It writes
the selected-pair JSONL and a summary sidecar with selected IDs, input
revisions, hashes and filter counts. For example:

```bash
uv run --locked sarvam-lora-select-pairs \
  --hindi-manifest "$HOME/datasets/part_a/manifest.jsonl" \
  --english-metadata-dir "$HOME/datasets/part_b/english_target_audio_silence_corrected/_meta" \
  --english-alignments-dir "$HOME/datasets/part_b/english_target_audio_silence_corrected/_meta_alignments" \
  --english-alignment-manifest "$HOME/datasets/part_b/english_target_audio_silence_corrected/_meta_alignments/manifest.json" \
  --english-synthesis-config "$HOME/datasets/part_b/config_part2_silence_corrected.json" \
  --part-a-revision 40c48b93d7fc6c4387d1b92b0e101ad8647b4459 \
  --part-b-revision 14d40e000520bc1aec1569d766969740a2363118 \
  --sample-size all --seed 42 \
  --word-span-policy repair --causal-filter \
  --output "$HOME/lora_runs/sarvam_global_lora_r32_v1/data/selected_training_pairs.jsonl"
```

`--word-span-policy repair` keeps records whose only defect is a zero-width or
clip-overrunning English word span (the strict default dropped 25,886 of
40,732 records for this). It widens/clamps the span *end* only; starts, and
therefore every text-stream frame, are unchanged. `--causal-filter` drops pairs
whose English starts before the Hindi speech or finishes before the last Hindi
word (24% of the old 2,000-pair sample finished early). Both are recorded in
the summary's `selection_options`, `word_span_repairs` and exclusion counts.

The default selection is deterministic for the pinned revisions and seed. The
summary JSON and a small selected-ID Part-A reference index are written next to
the JSONL. Copy all three files to the persistent `data/` directory named in
`.env`; the reference index lets local validation check the exact selected
source WAVs without needing the full 40,732-row source manifest. The field mapping in
`configs/sarvam_lora_r32.yaml` already matches this generated schema; do not
change it unless changing the generator's output schema. The selected manifest
is kept under persistent `$HOME/lora_runs`, while audio/token cache can live on
scratch. Audio WAVs are not part of the selection artifact and still need to be
staged and validated separately before tokenization or training. The
`sarvam-lora-stage-audio` command downloads only WAVs referenced by the selected
manifest, from the pinned dataset commits, and prompts for the Hindi and English
read tokens without saving or echoing them:

```bash
# Run on interiit-gpu inside tmux. Use the separately authorized dataset tokens
# when prompted; do not add them to .env or a shell command.
uv run --locked sarvam-lora-stage-audio \
  --manifest "$HOME/lora_runs/sarvam_global_lora_r32_v1/data/selected_training_pairs.jsonl" \
  --part-a-root "/mnt/localssd/$USER/datasets/part_a" \
  --part-b-root "/mnt/localssd/$USER/datasets/part_b" \
  --report "$HOME/lora_runs/sarvam_global_lora_r32_v1/data/audio_stage_report.json"
```

It is resumable and writes a sanitized report; any failed downloads must be
resolved before proceeding.

Edit `configs/sarvam_lora_r32.yaml` only when changing model/data locations:

1. Set `assets.base_checkpoint_repo` and
   `assets.base_checkpoint_revision` to identify the local base file's source.
   They can be changed for another compatible checkpoint.
2. The sample pins SHA-256 values for the base weights, upstream config, Mimi
   weights and tokenizer. When swapping the base checkpoint, update its repo,
   revision, path and expected SHA-256 together. Set that expected hash to
   `null` only if the new file has no trusted digest; it will still be
   fingerprinted for cache/run provenance. The matching local `upstream_config`
   is always inspected and architecture-checked.
3. Keep `expected_hibiki_revision` and `expected_support_assets_revision`
   aligned with the pinned loader/source API. These are not the base checkpoint
   repo/revision fields.
4. Confirm the competition data permissions and dataset lineage values.

The sample config writes the large token cache to local SSD and training
checkpoints/logs to persistent home storage. If changing those paths, keep
scratch data under `/mnt/localssd/$USER` and important resumable checkpoints
under `/home` or copy them off-node. The `hub.repo_id` and
`hub.adapter_directory` settings default to the existing private destination
and can be changed without editing Python. An opted-in upload fails closed for
blank/unsafe values, an unconfirmed/private repo, or an existing destination.

The selected Part-A reference index and pair manifest live under persistent
`$HOME/lora_runs`; the selected WAVs are staged under the two local-SSD audio
roots by the command above. Preserve the source and target repository-relative
audio paths under `PART_A_AUDIO_ROOT` and `TRAIN_AUDIO_ROOT`. Replace the
asset/data paths in `.env` with their exact local paths; relative paths in
`.env` are not expanded by the CLI. Then, **inside tmux on
`interiit-gpu`**, run:

```sh
uv run --env-file .env sarvam-lora validate --config configs/sarvam_lora_r32.yaml
uv run --env-file .env sarvam-lora inspect-sample --config configs/sarvam_lora_r32.yaml --index 0 --count 10 --svg "$HOME/lora_runs/sarvam_global_lora_r32_v1/inspection.svg"
uv run --env-file .env sarvam-lora prepare-tokens --config configs/sarvam_lora_r32.yaml --limit 4
uv run --env-file .env sarvam-lora train --config configs/sarvam_lora_r32.yaml --dry-run --limit 4
uv run --env-file .env sarvam-lora train --config configs/sarvam_lora_r32.yaml --limit 4 --max-steps 20
```

Only after the ten-pair inspection, dry-run and tiny overfit succeed, prepare
tokens for all selected pairs (omit `--limit`) and run the configured H100
pass. With micro-batch size 1 and gradient accumulation 8, one pass is
ceil(train_pairs / 8) optimizer steps; set `training.max_steps` from the
`train_pairs` count that `prepare-tokens` prints. The run writes one JSONL metric record
per optimizer step, including the pair IDs used at that step, plus a
`training_summary.json` recording pair coverage. `logs/train.jsonl` is an
append-only history (including smoke runs); `training_run.jsonl` contains only
the completed, non-dry-run steps for the final run ID and is the log uploaded.

```sh
uv run --env-file .env sarvam-lora prepare-tokens --config configs/sarvam_lora_r32.yaml
uv run --env-file .env sarvam-lora train --config configs/sarvam_lora_r32.yaml --push-to-hub
```

### Safe H100 performance tuning

The defaults favor a stable first run over maximum throughput: batch size 1
with accumulation 8 gives an effective batch of 8, and BF16 is used for the
base model while only FP32 LoRA matrices are trainable. Mimi is frozen and its
codes are precomputed under `torch.inference_mode()` into local-SSD cache; do
not wrap the trainable LM forward/backward pass in `no_grad`.

The pinned Moshi 0.2.13 `get_lora_moshi` ignores its `dtype` argument when it
creates fresh adapters; it leaves them in the frozen BF16 base dtype. The
loader explicitly casts only `lora_A`/`lora_B` parameters to the configured
FP32 trainable dtype after insertion, preserving the BF16 base weights.

The pinned Hibiki config also contains an empty `fuser`/conditioner object.
Moshi instantiates those modules even though it has no conditions, while
`LMModel.forward` asserts `fuser is None` when no condition tensors are passed.
The loader clears only provably empty conditioning objects; real conditioning
is preserved and remains an unsupported training path.

Text alignment uses `collision_policy: shift_forward` for the rare case where
floor-rounded adjacent words overlap on the 12.5 Hz grid. It preserves every
SentencePiece token and moves only the affected wordpiece run to the next free
frames; it never overwrites a token, trims audio, or changes the transcript.
Use `reject` to restore strict fail-closed behavior.

First compare the documented 20-step run's `timings_seconds.step_total` and
`memory_bytes.peak_allocated` in `logs/train.jsonl`. A reasonable full-pass
estimate is `250 × median(step_total)` from representative non-dry-run steps,
plus token preparation and data staging. There is no measured H100 wall time
yet, so do not treat a pre-run estimate as a benchmark. If the GPU has ample
memory headroom, a short controlled comparison of micro-batch 2 / accumulation
4 keeps the effective batch at 8 and may improve utilization; keep it only if
the validation, small overfit, peak memory, and step-time comparison all pass.
For that batch setting, use 125 steps for one pass through 2,000 pairs. Do not
enable gradient checkpointing or increase batch size blindly.

Equivalent module invocation:

```sh
uv run python -m sarvam_lora_sft.cli validate --config configs/sarvam_lora_r32.yaml
```

Only request a Hub write if it is explicitly intended and you have permission:

```sh
uv run --env-file .env sarvam-lora train --config configs/sarvam_lora_r32.yaml --push-to-hub
```

Hub upload is opt-in, reads `HF_TOKEN`/`HUGGINGFACE_HUB_TOKEN` or the protected
`~/.hf_token` file, verifies the configured destination repository is private,
and refuses overwrite. It uploads the adapter plus an explicit allowlist of
the selected pair JSONL, Part-A reference index, selection summary, per-step
training log, run metadata, and pair-coverage summary under
`training_artifacts/` inside the step directory in the private repo (default
`team2-2-59/sarvam_endterm_model`). It does **not** upload WAVs, base-model
weights, optimizer state, token cache, `.env`, or the resolved local config.
The JSONL contains selected bilingual training text and audio paths; upload it
only if the dataset permissions allow that storage, even in this private repo.
The sample config and tests do not perform Hub writes. If using `~/.hf_token`,
clear any stale token environment variable before upload so the uploader falls
back to the protected file.

## Augmentation, validation, W&B and loss curves

These are configured in `configs/sarvam_lora_r32.yaml`:

- `data.augmentation` augments only the Hindi source (`augment.py`: noise,
  reverb, gain, telephone band-pass, short dropouts; no time stretch/shift).
  `prepare-tokens` encodes `variants` seeded copies per training pair into
  `<cache_dir>/augmented/`; each epoch a pair uses the clean codes or one copy.
  The English target and its text stream are never changed. Re-run
  `prepare-tokens` after enabling it; training refuses to start if a variant
  is missing.
- `validation` holds `holdout_pairs` pairs out of training (seeded) and logs
  their loss at step 0 (the base model) and every `every_steps` to
  `logs/validation.jsonl`. `checkpoints/best_validation.json` names the best
  step; `checkpoint.keep_last` prunes older checkpoints but keeps that one.
- `wandb` streams train/validation losses, per-codebook losses, learning rate,
  gradient norm and throughput. Run `wandb login` once on the GPU node (the key
  goes to `~/.netrc`, never into the config).
- `curves/loss_curves.png` (train raw + EMA vs validation for total, text and
  audio loss, plus learning rate and gradient norm) is rewritten after every
  validation and logged to W&B at the end. Regenerate it any time with:

```sh
uv run --env-file .env sarvam-lora plot-curves --config configs/sarvam_lora_r32.yaml
```

## Loss ablation: native vs custom loss

Two configs differ only in the loss (and their names/output directories):

| Run | Config | Objective |
|---|---|---|
| A | `configs/sarvam_lora_r32.yaml` | native multistream CE |
| B | `configs/sarvam_lora_r32_critical.yaml` | native + critical-token weighting from `LOSS_SPEC.md` |

Run B weights the text CE as `w_t = min(w_max, 1 + beta_number*n_t +
beta_critical*c_t)`, `L_text = sum(m*w*CE)/sum(m*w)`. `n_t` marks numbers,
amounts (lakh/crore, rupees), dates; `c_t` marks negation, modality, conditions
and correction words. Tags come from an exact lexicon match on the reference
English words (`critical_tokens.py`; about 11% of target words). Entity
weighting stays 0 because there are no verified entity spans, and the
entity/intent auxiliary heads are not used. Audio loss is unchanged. With the
weighting disabled the loss is bit-identical to the native loss (tested).

Both runs log the run's own loss plus `native_*` losses and
`critical_text_loss` (plain CE on tagged tokens), so they can be compared even
though their training objectives differ. They share the token cache, seed,
data, augmentation and validation split, so prepare tokens once:

```sh
uv run --env-file .env sarvam-lora prepare-tokens --config configs/sarvam_lora_r32.yaml
uv run --env-file .env sarvam-lora train --config configs/sarvam_lora_r32.yaml
uv run --env-file .env sarvam-lora train --config configs/sarvam_lora_r32_critical.yaml
uv run --env-file .env sarvam-lora compare-runs \
  --run "native=$RUN_OUTPUT_DIR/native" \
  --run "critical=$RUN_OUTPUT_DIR/critical" \
  --out "$RUN_OUTPUT_DIR/compare_native_vs_critical.png"
```

In W&B both runs are in the `loss-ablation` group. Compare `val/native_*`
and `val/critical_text_loss`, not `val/total_loss`.

## Tests and lock

```sh
uv run pytest
uv lock --check
```

The tests use synthetic/local fixtures and do not load pretrained weights or
need Hub credentials. Keep quick imports/config tests on login if needed, but
run manifest/audio checks, Mimi tokenization, inspection and training on the
GPU node rather than doing data compute on login.

## Code organization

The source trainer is intentionally kept as `trainer.py` in this port to avoid
behavior changes while separating the project. Its training loop, token-cache
preparation, sample inspection, and timeline helpers share internal orchestration
and config assumptions; this port preserves the tested implementation instead
of moving those APIs during packaging.

## License and provenance

See [`NOTICE.md`](NOTICE.md). The submission ZIP has no base weights or audio;
the separate GPU bundle contains selected-pair metadata only. No new code
license is asserted.
