# LoRA `v1` (`v7`) Training Artifacts

- **Codebase:** `code/training/sarvam_lora_v7/` (`r = 64`, `scaling = 2.0`, `354` linear modules / `148.63M` params, `OneCycleLR max_lr = 3.0e-5`, `2,550` steps, `causal_offset` head-trimmed targets)
- **Configs Staged (`configs/`):** `sarvam_lora_v7.yaml`, `sarvam_lora_v7_critical.yaml`, `sarvam_lora_r32.yaml`, `sarvam_lora_r32_critical.yaml`
- **Design Decisions:** `V7_DECISIONS.md`
- **Training & Validation Curves (`curves/` & `wandb_report/`):** `train_total_loss.png`, `train_text_loss.png`, `val_total_loss.png`, `val_text_loss.png`, `val_audio_loss.png`, `grad_norm.png`, `learning_rate.png`, `peak_vram_gb.png`, `step_seconds.png`, plus full W&B LaTeX export (`wandb_report/`).
- **Official `1,998`-Clip Test Outcome:** `MetricX = 9.09`, `chrF++ = 61.22`, `MQM = 69.3`, `T3 Critical = 0.741`, `I1 Intent = 0.262`, `I2 Contradiction = 0.349`, `I3 Neg Flip = 0.285`, `E1 Recall = 0.551`, `E2 Precision = 0.619`, `LAAL = 3.51 s`, `L2 End = 2.02 s`, `L3 Ctx = 2.03 s`, `UTMOS = 2.95*` *(pre click-fix)*, `DNSMOS = 3.31*`, `Pauses/min = 4.91`.
