# Training logs: Sarvam Hindi→English S2ST (Hibiki-Zero 3B + LoRA, then RL)

These are all the training logs kept during the project, in project order. They are meant to sit inside `code/training_logs/` of the end-term
submission, which says "training logs … any layout".

**Integrity:**
- Every log file is a copy of the original run output. For this submission, owner handles in paths, source columns and log text were replaced with the team repo names; `MANIFEST_sha256.tsv` gives the size and SHA-256 of each shipped (redacted) file.
- `MANIFEST_sha256.tsv` gives each file's size, SHA-256 and exact source.
- Only this README and the manifest were written new; the manifest hashes refer to the shipped redacted files.

## Sources (pinned revisions)

| Repo (private) | Revision |
|---|---|
| `team2-2-59/sarvam_endterm_model` | `d11f5f7adddd4e9d96666d8ca810815b232e44fd` |
| `team2-2-59/sarvam_endterm_model` | `bf5e2a5fdca9030571497fefe3d927a200fe2456` |
| `team2-2-59/sarvam_endterm_model` | `5dd646dc9768e1c1fc0690c04f25a88f05f88368` |
| Laptop (W&B offline run of v9, never stored on the Hub) | `error_analysis\v9logs\sarvam_v7_data\v9\v9_full_logs` |

## Layout

| Folder | Run | Contents | Source path |
|---|---|---|---|
| `01_v7_sft/hf_step_00002550/` | v7 SFT LoRA (r64), checkpoint step 2550 | `train.jsonl` and `training_run.jsonl` (per-step losses), `validation.jsonl`, `training_summary.json`, `run_metadata.json`, pair summaries | base-checkpoint `lora_adapters/sarvam_lora_v7/step_00002550/training_artifacts/` |
| `02_v9_sft/hf_step_00001500/` | v9 SFT, checkpoint step 1500 (the kept one) | same set as v7 | base-checkpoint `lora_adapters/v9_full/step_00001500/training_artifacts/` |
| `02_v9_sft/full_run_local_wandb/` | v9 full run to step 2100 | `logs/train.jsonl` (2,100 steps), `logs/validation.jsonl` (15 evals), `best_validation.json`, W&B offline run `offline-run-20261201_143502-f6d9014f…` | laptop |
| `02_v9_sft/analysis_trials/` | v9 build summary plus quick tests of the partial-FT trials | `build_summary.json`, `pft_trials_*`, `v9full_qt_*` | base-checkpoint `lora_adapters/v9_full/analysis/` |
| `03_v10_sft/hf_step1050/` | v10 SFT (new LoRA stacked on dep040), step 1050 | `logs/validation.jsonl`, `best_validation.json`, `metadata.json`, `resolved_config.json` | v10 repo |
| `04_rl_gspo/training_logs/` | RL runs: lr 3e-6 (main), lr 1e-5 (trial), cont250 (continuation) | `rl_train_*.jsonl` (per-update), `train_*.log`, `rl_dev.jsonl`, ablation and selection logs, `val_results_all.*`, provenance | s2st-rl `training/logs/` |
| `04_rl_gspo/training_runs/` | RL run records | `config.json`, `latest.json`, `train_result.json` for each run | s2st-rl `training/runs/` |
| `04_rl_gspo/repo_logs/` | RL setup, prep and smoke-test logs, and early per-update logs | `prep/`, `smoke/`, `rl_train_*.jsonl`, `rl_dev.jsonl` | s2st-rl `logs/` |

## Not included, and why

- **x0.65 and dep040:** no training of their own. Both are the v9 step-1500 adapter scaled afterwards; see `SCALED_FROM.json` in their repos.
- **v10 per-step training loss:** never uploaded. Only its validation log is on the Hub.
- **v8, partial-FT trials and v9nf:** their logs were on a node SSD that was lost (see the project report); only their scores survive, in `02_v9_sft/analysis_trials/`.
- **Training-pair manifests** (`training_pairs*.jsonl`, `validation_pairs.jsonl`): a separate deliverable, not logs.
- **Evaluation results:** a separate deliverable, not training logs.
