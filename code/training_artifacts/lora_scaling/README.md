# LoRA Weight Scaling & Decoding Calibration Artifacts (`×0.65` & `dep040 @ temp 0.6`)

- **Codebase:** `code/training/lora_scaling/` (`1_lora_scaling/`, `2_per_module_scaling/`, `3_audio_temperature/`, `common_eval/`)
- **Validation Sweep (`1,053` speech + `40` noise clips):** Documented in full in `CHAT_CONTEXT_scale_sweep_to_dep040.md` and plotted in `curves/fig_lora_scaling_utmos.png` (`×0.40..×1.00`):
  - **Uniform `×0.65`:** `Intent = 0.504`, `MetricX = 7.039` (`-0.224` vs. Base, `95% CI [-0.41, -0.02]`), `0/40` noise-only triggers, `LAAL = 4.68 s`, `Pauses/min = 2.61`.
  - **Per-Module + Audio Temp (`dep040 @ temp 0.6` / `v9_best`):** `depformer ×0.40`, temporal/`text_linear ×0.65`, audio generation `temp = 0.6` (`LM_GEN_OVERRIDE.json`), exported as `namang34/sarvam-hibiki-v9-lora-dep040-ta060@319c5bd1`. Validation: `UTMOS = 3.933`, `DNSMOS = 3.391`, `Spoken MetricX = 7.45`, `Intent = 0.477`.
- **Official `1,998`-Clip Test Scores (`Base -> v9 -> ×0.65 -> dep040 @ 0.6`):**
  - `×0.65`: `MetricX = 7.77`, `chrF++ = 64.47`, `MQM = 56.6`, `T3 Critical = 0.647`, `I1 = 0.428`, `I2 = 0.327`, `I3 = 0.271`, `E1 = 0.583`, `E2 = 0.657`, `LAAL = 4.72 s`, `UTMOS = 3.83`, `DNSMOS = 3.40`, `Pauses = 2.36/min`.
  - `dep040 @ 0.6` (`v9_best`): **`MetricX = 7.48`**, **`chrF++ = 65.10`**, **`MQM = 55.0`**, **`T3 Critical = 0.647`**, **`I1 = 0.434`**, `I2 = 0.319`, **`I3 = 0.240`**, **`E1 = 0.601`**, **`E2 = 0.664`**, `LAAL = 4.54 s`, **`UTMOS = 3.96`**, **`DNSMOS = 3.42`**, **`Pauses = 2.29/min`** (plotted in `curves/fig_latency_accuracy_tradeoff.png`).
