# v7 training decisions (built from v3 after research)

Status: discussion in progress. Nothing is built yet. Every item is finalized only after it has been checked against sources.

## Finalized

| # | Item | v3 now | v7 decision | Evidence (verified) |
|---|---|---|---|---|
| 1 | Audio codebook weights | All 16 equal | **Code 1 (semantic) ×100, codes 2–16 ×1**, normalized | Moshi paper §4.4 "αk is set to 100 for semantic tokens, and 1 for acoustic ones"; Moshi Table 6 (weight 1→100 improved intelligibility, NLL 4.09→3.65); moshi-finetune example config `first_codebook_weight_multiplier: 100`; your team's run_a used 100 |
| 2 | Text padding weight | 1.0 | **0.5 for PAD (id 3) and EPAD (id 0)** — needs small code change (v3 only covers PAD) | moshi-finetune code: both padding ids × `text_padding_weight` (default 0.5); Moshi paper "reduce their weight by 50%" |
| 3 | Text vs audio balance | 1 : 1 | **1 : 1 (no change)** | Moshi Eq. 7 "same importance to the text token … and the combined audio tokens"; moshi-finetune `text_loss + audio_loss` |
| 4 | LoRA scaling | 2.0 | **2.0 (no change)** | Moshi LoRALinear docstring "keep it to 2.0 and sweep over learning rate when changing the rank"; moshi-finetune default/example 2.0 |
| 5 | LoRA placement | All linear layers | **All linear layers, embeddings frozen (no change)** | Moshi `get_lora_moshi` → `replace_all_linear_with_lora`; moshi-finetune README "LoRA all the other linear layers" |
| 6 | End markers | Input EOS 2048 + text EOS | **No change; markers added automatically by the training code (nothing to add to the dataset)** | Hibiki-Zero inference code: same frame formula `min(ceil(dur×12.5), T−1)` and value 2048; text EOS = `eos_id()` used to crop output; paper "Explicit EOS tokens are inserted in both input and text streams"; 9 marker tests pass |
| 7 | Learning rate | 5e-5 (unresearched) | **Measure: 3 short runs × 200 steps at 2e-6 / 1e-5 / 3e-5; pick lowest validation loss (prefer lower if close). If 3e-5 wins → also test 6e-5; if 2e-6 wins → also test 1e-6.** Runs after prepare-tokens, before run 1, using final rank and pairs-per-step | moshi-finetune README "Recommended starting value: 2e-6"; code default 1e-4; Hibiki-Zero full training 3e-5 (SFT polish 1e-6); team: 1e-4 destroyed fluency (8-clip test), 3e-5 overfit after ~1k steps (old data); "Learning Rate Matters" (2026): tune LR |

| 8 | Pairs processed at once (micro-batch) | 1 | **Measure 1 / 4 / 8 in the smoke test; use the fastest that stays under ~60 GB peak** (speed only; does not change what the model learns) | Teammate's run: 14.2 GB peak at micro-batch 1; moshi-finetune README: 16 × 100 s clips in 39.6 GB on one H100; Moshi `lm.py` masks padded (−1) positions |

| 9 | LoRA rank | 32 (no source) | **64** | moshi-finetune code default 64, example 128 (for 7B, width 4096 → ~64 at width 2048), README "≤128"; "LoRA Without Regret": too-small rank runs out of capacity on larger datasets; MiLorE-SSL / MoLoRA: speech tasks benefit from more LoRA capacity. Not proven better than 32 on this task. Run outputs go to local SSD (checkpoints ~2 GB) |

| 10 | Pairs per optimizer step (effective batch) | 8 (chosen to make 250 steps = 2,000 pairs) | **16** (micro-batch × accumulation = 16; ~2,550 steps per epoch). LR test shortened to 150 steps per value | moshi-finetune example batch 16 (×100 s clips); Hibiki-Zero SFT batch 16; "LoRA Without Regret": LoRA suffers only at very large batches. Reasons for 16: noisy data, smoother curves for the run-2 decision and the LR test |

| 11 | Weight decay | 0.0 (no source) | **0.1** | moshi-finetune default/example 0.1; Hibiki-Zero "AdamW, weight decay 0.1". Effect is small: lr × wd per step, < 1% shrink over an epoch |

| 12–13 | Learning-rate schedule (warmup + end value) | 20-step linear warmup, cosine to 10% (no source) | **Kyutai's exact `OneCycleLR(pct_start=0.05)`**: starts at peak/25, smooth rise to peak at 5% of steps (~127), cosine down to ~0 | moshi-finetune `train.py` uses `OneCycleLR(... pct_start=args.optim.pct_start)`, config `pct_start: 0.05`; schedule verified by running it locally for 2,550 steps |

| 14 | Epochs | 250 steps (2,000 test pairs only) | **1 epoch ≈ 2,550 steps** (fixed before the run; the schedule ends exactly there). Best-validation checkpoint kept | moshi-finetune recipe 2,000 steps; base already translates (adjustment, not new training); time limit |

| 16 | Augmentation (Hindi side only) | Gain −9..+6 dB, generated noise 5–20 dB SNR, reverb, phone band-pass, dropouts, polarity; ~53% of examples augmented | **Keep v3's augmenter; widen gain to −24..+6 dB** (Moshi's quiet end; upper end kept at +6 to avoid clipping). Generated noise only (no outside noise recordings) | Moshi §4.4 (verbatim): gain −24..+15 dB 50%, DNS noise 30% (−30..+6 dB), echo+reverb 30%, user stream only; Hibiki / Hibiki-Zero: "noise augmentation on the source audio" (no parameters). Rule: "Only your Part A dataset may be used for training" → avoid outside noise recordings |

| 18 | Text temperature (evaluation only, not training) | 0.8 | **After training, test text temperature 0.8 / 0.6 / 0.4 / 0.2 (audio 0.8) on ~30–50 clips; keep the best for the submission; report base with default and best** | Checkpoint config and Hibiki-Zero paper: 0.8, top-k 250; rules: "decoding settings are free" |

| 19 | Optimizer beta2 (AdamW) | 0.999 (PyTorch default) | **0.95** (betas 0.9, 0.95) — small code change to make it configurable. *Found while building:* Kyutai's `OneCycleLR` defaults also **cycle beta1** 0.95 → 0.85 (at the LR peak) → 0.95; v7 uses the same scheduler, so it behaves identically (verified by running it) | moshi-finetune `AdamW(..., betas=(0.9, 0.95), eps=1e-08)`; Hibiki-Zero "AdamW, weight decay 0.1, betas (0.9, 0.95)" |

| 20 | Gradient clipping | max norm 1.0 | **1.0 (no change)** | moshi-finetune `max_norm` default 1.0 |

## Code changes needed for v7 (from the decisions above)
- Loss: codebook weights [100, 1×15] normalized; text padding weight 0.5 applied to **PAD and EPAD**
- Scheduler: replace the custom warmup/cosine with `OneCycleLR(pct_start=0.05)`
- Optimizer: configurable betas, set (0.9, 0.95); weight decay 0.1
- Config: rank 64, micro-batch × accumulation = 16, max_steps = 1 epoch, LR from the test
- Augmentation: gain range −24..+6 dB
- Validation: read the team's validation split (item 17)
- Learning-rate test command (150 steps × 3 values, pick by validation loss)
- Smoke-test additions: base-model marker check, micro-batch 1/4/8 timing
- Base-model latency measurement (item 15)

## On hold
- **15. Causal filter (drop vs shift English later):** waiting for the base model's latency measurement.
- **17. Validation set:** use the team's own train / validation / test split. Waiting for: the split's format, and confirmation that validation pairs have English audio + word timings. Random 100-pair holdout will be removed.

## To discuss (in order)
11. Weight decay
12. Warmup
13. Learning-rate floor
14. Epochs
15. Causal filter: drop vs shift English later — **parked until the base model's latency is measured**
16. Augmentation strength
17. Validation set
18. Text temperature (evaluation)

## Added to the smoke test
- **Marker check on the real base model:** measure the unchanged base model's predicted probability of the text end token at our end frame, and its behaviour around the input-end marker. High confidence = Sarvam trained with the same convention.
- Batch comparison (micro-batch 1 / 4 / 8): seconds per step and peak memory.
- Use `--limit 10` with at least one ~60 s clip (exercises validation and worst-case memory).

## First job after the smoke test
- Measure the base checkpoint's latency (start lag, end offset) on ~20 test clips — needed for item 15 and for the "before" scores.
