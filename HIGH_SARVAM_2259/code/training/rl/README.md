# RL stage for the streaming Hindi→English S2ST model (Hibiki-Zero 3B, v2_best start)

GRPO-style RL with a rank-16 LoRA on the temporal transformer. The method, seeds, configs and reproducibility notes are in `TRAINING_RL.md`; the full specification is in `docs/`.

## Layout

- `rl/`: Python package.

  | Stage | Modules |
  |---|---|
  | Data prep | `prep`, `clipprep` |
  | Generation | `gen` |
  | Rewards and advantages | `rewards`, `advantages` |
  | Policy, loss, trainer | `policy`, `loss`, `train` |
  | Probe | `probe` |
  | Dev eval and selection | `dev_eval`, `select` |
  | Export and official eval | `final_weights`, `final_eval_driver` |
  | Comparison | `compare_final` |
  | Safety | `hub` (private-repo guard), `safety` (write roots, disk guard), `timing` (audio vs text) |

- `scripts/`: entry points, run in order on the GPU node:
  1. `setup_env.sh`
  2. `01_prep.sh`
  3. `02_smoke.sh`
  4. `03_full.sh`
  5. `04_final_weights.sh`
  6. `05_final_eval.sh`
- `vendor/`: copies of the team's `fast_suite.py`, `silence_v9.py`, `build_align_map.py` and `tag_entities.py`.
- `tests/`: CPU tests. Run them with `python -m pytest tests`.
- `configs/rl.env`: all settings. It holds no secrets: tokens go in `~/.rl_secrets` on the cluster.

The data inputs (8k prompt manifest, val/test splits, entity file, per-record eval results) are not included. They come from the team's HF dataset and the results repo `team2-2-59/sarvam_endterm_model`.
