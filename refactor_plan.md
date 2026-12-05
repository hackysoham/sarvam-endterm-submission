# v7→v1, v9→v2 Refactoring Plan

## Files to Rename

### v7 → v1 (in sarvam_lora_v1 and sarvam_lora_v2 configs)
- `training/sarvam_lora_v1/tests/test_v7_settings.py` → `test_v1_settings.py`
- `training/sarvam_lora_v1/configs/sarvam_lora_v7.yaml` → `sarvam_lora_v1.yaml`
- `training/sarvam_lora_v1/configs/sarvam_lora_v7_critical.yaml` → `sarvam_lora_v1_critical.yaml`
- `training/sarvam_lora_v2/tests/test_v7_settings.py` → `test_v1_settings.py`
- `training/sarvam_lora_v2/configs/v7/sarvam_lora_v7.yaml` → `v1/sarvam_lora_v1.yaml`
- `training/sarvam_lora_v2/configs/v7/sarvam_lora_v7_critical.yaml` → `v1/sarvam_lora_v1_critical.yaml`

### v9 → v2 (silence, tests, configs)
- `training_pair_construction/silence_v9.py` → `silence_v2.py`
- `training/sarvam_lora_v2/tests/test_silence_v9.py` → `test_silence_v2.py`
- `training/sarvam_lora_v2/src/sarvam_lora_sft/silence_v9.py` → `silence_v2.py`
- `training/sarvam_lora_v2/configs/v9_full.yaml` → `v2_full.yaml`
- `training/rl/vendor/silence_v9.py` → `silence_v2.py`
- `training/rl/tests/test_v9hub_l14.py` → `test_v2hub_l14.py`
- `training/rl/rl/v9hub.py` → `v2hub.py`
- `training/lora_scaling_bundle/1_lora_scaling/cap_sweep_v9.py` → `cap_sweep_v2.py`
- `training/lora_scaling_bundle/1_lora_scaling/plot_scale_curve.py` → `plot_scale_curve.py` (update refs)
- `training/lora_scaling_bundle/2_per_module_scaling/adapter_anatomy.py` → `adapter_anatomy.py` (update refs)

## Code References to Update

### Python files (imports, comments, docstrings, variable names)
- `training_pair_construction/__init__.py`: `from .silence_v9 import` → `from .silence_v2 import`
- `training_pair_construction/causal_pairs.py`: imports from silence_v9, SILENCE_POLICY_V9, SILENCE_POLICY_NAME
- `training_pair_construction/causal_offset.py`: v9 references
- `training/sarvam_lora_v1/src/sarvam_lora_sft/diagnostics.py`: "v7 diagnostics"
- `training/sarvam_lora_v1/src/sarvam_lora_sft/causal_pairs.py`: v9 refs
- `training/sarvam_lora_v1/src/sarvam_lora_sft/causal_offset.py`: v9 refs
- `training/sarvam_lora_v1/src/sarvam_lora_sft/trainer.py`: v9 refs
- `training/sarvam_lora_v1/src/sarvam_lora_sft/text_mfa_map.py`: "v9 final dataset"
- `training/sarvam_lora_v1/src/sarvam_lora_sft/target_groups.py`: "v9:"
- `training/sarvam_lora_v1/src/sarvam_lora_sft/manifest.py`: v9 refs
- `training/sarvam_lora_v1/src/sarvam_lora_sft/data.py`: v9 refs
- `training/sarvam_lora_v2/src/sarvam_lora_sft/` (same files as v1)
- `training/sarvam_lora_v2/tests/test_v7_settings.py`: all v7 refs
- `training/sarvam_lora_v2/tests/test_silence_v9.py`: imports, v9 refs
- `training/sarvam_lora_v2/tests/test_evaluation.py`: "sarvam_lora_v7"
- `training/rl/vendor/build_align_map.py`: "v9 silence plan", sarvam_v7_data
- `training/rl/vendor/tag_entities.py`: sarvam_v7_data
- `training/rl/vendor/fast_suite.py`: v7, sarvam_v7 refs
- `training/rl/rl/v9hub.py`: module name, class names
- `training/rl/tests/test_v9hub_l14.py`: imports, v9 refs
- `training/lora_scaling_bundle/common_eval/rebuild_calibrated.py`: "v7 clips"
- `training/lora_scaling_bundle/common_eval/fast_suite.py`: env vars SARVAM_V7_*
- `training/lora_scaling_bundle/common_eval/eval_par.py`: v9 refs, env vars
- `training/lora_scaling_bundle/2_per_module_scaling/part_round.py`: env vars
- `training/lora_scaling_bundle/1_lora_scaling/cap_sweep_v9.py`: v9 refs
- `training/lora_scaling_bundle/1_lora_scaling/plot_scale_curve.py`: v9 refs
- `training/lora_scaling_bundle/2_per_module_scaling/adapter_anatomy.py`: "v9's"

### YAML Config files
- `training/sarvam_lora_v1/configs/sarvam_lora_v7.yaml`: name, run_name, group, tags, adapter_directory, output_dir
- `training/sarvam_lora_v1/configs/sarvam_lora_v7_critical.yaml`: same
- `training/sarvam_lora_v2/configs/v7/sarvam_lora_v7.yaml`: same
- `training/sarvam_lora_v2/configs/v7/sarvam_lora_v7_critical.yaml`: same
- `training/sarvam_lora_v2/configs/v9_full.yaml`: all v9 refs, paths, names

### Environment Variables (in lora_scaling_bundle scripts)
- SARVAM_V7_ROOT → SARVAM_V1_ROOT
- SARVAM_V7_DATA → SARVAM_V1_DATA
- SARVAM_LORA_FINETUNING stays (path to lora_finetuning)
- FAST_SUITE_SSD stays
- JUDGE_SSD stays
- PART_ROUND_SSD stays
- EVAL_SSD stays