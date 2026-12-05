# LoRA scaling bundle (v2 adapter -> x0.65 -> dep040 @ temp 0.6)
Full story + all result tables: CHAT_CONTEXT_scale_sweep_to_dep040.md

1_lora_scaling/       uniform scale: make_scaled_adapter.py (lora_B x s), run_scale_lane.sh (generate on val),
                      score_scale_sweep.sh + judge_intent_sweep.* (metrics + LLM intent judge), plot_scale_curve.py,
                      round2/3_launch.sh, eval_scaled*.sh (official test eval of x0.65)
2_per_module_scaling/ adapter_anatomy.py (per-module |dW|/|W|), part_round.* / run_part_lane.sh (text/dep/top variants),
                      judge_parts.sh, score_partial.sh, fs_compare_partial.py, start_part_round4.sh
3_audio_temperature/  temp_test/lane/score.sh (x0.65 @ 0.6/0.7), combo_prep/lane.sh (dep040 @ 0.6, LM_GEN_OVERRIDE.json),
                      audio_fix.sh + utmos_fix.sh (Whisper/UTMOS scoring), eval_combo*.sh (official test eval)
common_eval/          fast_suite.py (validation generator, --temp-audio flag), eval_par.* (parallel scoring),
                      eval_shards_only.sh, rebuild_calibrated.py, evaluation.py (applies LM_GEN_OVERRIDE.json)

Scripts expect the repo layout ~/sarvam_v1/lora_finetuning/{cluster,src} and /mnt/localssd/$USER. No secrets inside:
tokens/keys are asked at hidden prompts.
