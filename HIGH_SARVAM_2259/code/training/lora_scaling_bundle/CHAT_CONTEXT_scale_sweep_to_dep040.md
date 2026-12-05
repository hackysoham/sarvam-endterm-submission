# Context handoff: from the LoRA-scale sweep to the dep040 official eval

**Scope.** This file covers one chat session (2026-12-02 to 2026-12-03). Earlier work lives in other chats: the v7/v2 SFT runs, the data build and the RL research. That work is summarised only as background in section 1.

**Times.** All times are IST. The cluster node clock is IST − 5:30.

---

## 0. Index: what happened, in order

| # | When (IST) | Phase | What was done | Outcome |
|---|---|---|---|---|
| 1 | 12-02 day | Background | v2 SFT (LoRA r64) evaluated officially | v2 beats base on intent, loses on MetricX, latency and audio |
| 2 | 12-02 afternoon | LoRA-scale sweep, rounds 1–2 | Blend v2 into base: W + s·ΔW, on validation | Round 1 picked ×0.70; round 2 picked **×0.65** |
| 3 | 12-02 evening | Scale curve (round 3) | Added ×0.50, 0.60, 0.80, 0.90; plotted the curve | MetricX minimum and intent peak are both near 0.65 |
| 4 | 12-02 night | Official eval venv | Rebuilt the eval venv on the GPU-node SSD (not the login node) | "setup OK" |
| 5 | 12-02 night → 12-03 02:44 | **Official test eval of ×0.65** | 6 shards, calibrated rebuild, parallel scoring (eval_par) | Intent 0.317→0.428 vs base; MetricX 7.77 (base 7.66) |
| 6 | 12-03 ~02:50 | Environment check | Rescored 50 v1 clips in the new venv vs the old one | Identical except the LLM judges, which are not repeatable |
| 7 | 12-02 night | Research | Per-module scaling literature plus adapter anatomy | Plan: scale the text head and depformer separately |
| 8 | 12-03 02:46 | Incident | Job 6976 cancelled by root (SSD over 500 GB) | Freed 77 GB; new job 7238 |
| 9 | 12-03 day | **Per-part scaling round** (validation) | text040/100, dep040/100, top040 vs ×0.65 | Nothing clearly beats ×0.65; dep040 is better on audio and latency |
| 10 | 12-03 day | **Audio-temperature test** (validation) | ×0.65 at temperature 0.6 and 0.7 (default 0.8) | 0.6 improves UTMOS and spoken MetricX, but costs latency |
| 11 | 12-03 afternoon | **Combo: dep040 + temperature 0.6** (validation) | Generated and fully scored | **Winner**: better than ×0.65 on almost everything |
| 12 | 12-03 afternoon | **Error analysis** | Why intent and entities still fail | Main cause: misheard rare words and names, not truncation |
| 13 | 12-03 19:19 → ~midnight | **Official test eval of dep040 at temperature 0.6** | Same pipeline as #5 | **Running**; ETA about 23:45 to 00:00 |

---

## 1. Background (before this chat)

**Task.** Inter IIT Sarvam challenge: Hindi→English simultaneous speech-to-speech translation.
- Base model: Sarvam's Hibiki-Zero 3B (`namang34/sarvam-base-checkpoint`, rev 9098f96).
- KPI weights: Translation 12, Intent 18, Entity 18, Latency 16, Audio 6.

**Model anatomy (Moshi/Hibiki multistream).**
- The temporal transformer plus `text_linear` produce the text token. That token is a word or a PAD, so it also sets the timing.
- The depformer produces the 16 audio codebooks, conditioned on the text token.

**v2 SFT.** LoRA rank 64, scaling 2, 354 modules (708 tensors).
- 33,587 training clips and 1,095 validation clips.
- Entities and numbers weighted 2×.
- Trained 2,100 steps (about 1 epoch, 2 h 12 min, one-cycle LR). The checkpoint used is step 1500.
- Train and validation loss both about 1.69, so no overfitting.
- The synthetic data already included entities, intent, long digit strings, names and places.

**Official results before this chat** (test set: 1,998 clips = 1,408 real + 590 synthetic, test-ID sha `2910825e`):

| Metric | Base | v2 (×1.0) |
|---|---|---|
| MetricX (lower is better) | 7.66 | 8.39 |
| chrF | 62.07 | 61.95 |
| MQM | 61.9 | 59.0 |
| Intent I1 | 0.317 | 0.399 |
| LAAL, s (lower is better) | 3.89 | 5.44 |
| UTMOS | 3.81 | 3.71 |
| Pauses per minute | 3.75 | 4.76 |

**Takeaway.** v2 learned intent but made translation, latency and audio worse. The idea that followed was to blend it back toward base.

**RL plan** (designed, not built): GRPO with a GSPO sequence-level switch, no KL, group size 6.
- Reward: QE-MetricX + LAAL + entity/number match + a silence penalty.
- See `sft_rl_target_audio.md` and memory `rl-plan-hibiki-zero`.
- RL would start from whichever adapter wins here.

---

## 2. LoRA-scale sweep (validation)

**Method.** Multiply `lora_B` by s, so the merged weight is W + s·ΔW (WiSE-FT style).
- Validation set: 1,053 speech clips plus 40 noise-only clips. Intent is judged on 500 clips.
- Scripts: `run_scale_lane.sh`, `score_scale_sweep.sh`, `judge_intent_sweep.py`.

**Selection rule, fixed before the results:**
1. Intent within 0.02 of v9.
2. Then the best MetricX + QE.
3. Then latency and pauses.
4. Exclude any scale that talks over the noise-only clips.

| Scale | Intent | MetricX ↓ | QE ↓ | chrF | LAAL s ↓ | Pauses/min ↓ |
|---|---|---|---|---|---|---|
| 0 (base) | 0.388 | 7.263 | 6.91 | 57.98 | 4.20 | 4.04 |
| ×0.40 | 0.348 | 8.094 | 7.61 | 60.89 | 3.94 | 0.78 |
| ×0.50 | 0.428 | 7.528 | 7.14 | 63.0 | 4.22 | 1.53 |
| ×0.55 | 0.418 | 7.380 | 7.00 | 63.94 | 4.38 | 1.86 |
| ×0.60 | 0.456 | 7.290 | 6.95 | 64.2 | 4.54 | 2.12 |
| **×0.65 (picked)** | **0.504** | **7.039** | **6.71** | 64.96 | 4.68 | 2.61 |
| ×0.70 (round-1 pick) | 0.500 | 7.084 | 6.80 | 65.09 | 4.97 | 3.04 |
| ×0.75 | 0.484 | 7.105 | 6.78 | 65.32 | 5.15 | 3.39 |
| ×0.80 | 0.480 | 7.075 | 6.85 | 65.4 | 5.35 | 3.81 |
| ×0.85 | 0.514 | 7.105 | 6.87 | 64.74 | 5.57 | 4.18 |
| ×0.90 | 0.492 | 7.270 | 6.98 | 64.6 | 5.55 | 4.53 |
| 1.0 (v9) | 0.464 | 7.597 | 7.33 | 63.68 | 5.47 | 4.96 |

- ×0.65 vs base, paired MetricX: −0.224, 95% CI [−0.41, −0.02]. ×0.65 is the only scale that is significantly better than base.
- Noise clips where the model spoke words: ×0.65 0/40, v2 1/40.
- Curve plot: `D:\Finetuning Sarvam\scale_curve.png` and `scale_curve_table.csv` (data in `curve_data\`). Latency and pauses rise steadily with scale.

**Fixes found along the way:**
- The intent judge needed an `x-opencode-session` header.
- One LLM key failed because its account is restricted to EU/US models.
- `fast_suite` had counted repeated EOS tokens as words. Fixed earlier; any RL reward must also drop EOS pieces.

---

## 3. Official test eval of ×0.65

**Pipeline** (reused for dep040):
1. Run `evaluation/run_eval.py` as 6 staggered streaming shards (Stage A, offline).
2. Run the calibrated rebuild (`rebuild_calibrated.py`, 0.0248 s per frame, exact chunk snap).
3. Score. Stages: Whisper large-v3 ASR, Hindi ASR, MetricX, LLM judges (MQM, intent, entity), latency (IndicTrans L3), DNSMOS and UTMOS.

**Speed-ups that don't change results:**
- `eval_par.py` scores 250-clip chunks while generation is still running, then splits what's left across 4 workers and merges the results.
- Patched a DNSMOS thread oversubscription: 12.2 s → 1.7 s per clip, identical scores.
- The eval venv was rebuilt with uv on `/mnt/localssd` (no compute on the login node).

**Result** (finished 12-03 02:44; files in `~/eval_runs/v2x065_cal_2910825e`):

| Metric | Base | v2 | **×0.65** |
|---|---|---|---|
| MetricX ↓ | 7.66 | 8.39 | 7.77 |
| chrF | 62.07 | 61.95 | **64.47** |
| MQM | 61.9 | 59.0 | 56.6 |
| Intent I1 | 0.317 | 0.399 | **0.428** |
| LAAL s ↓ | 3.89 | 5.44 | 4.72 |
| UTMOS | 3.81 | 3.71 | 3.83 |
| DNSMOS | – | – | 3.40 |
| Pauses/min ↓ | 3.75 | 4.76 | **2.36** |

Entities improved too. ×0.65 is much better than v2 overall. Against base it is roughly even on MetricX and worse on LAAL.

**Environment check** (50 clips, old venv vs new venv):
- ASR, latency, chrF, entities and UTMOS were identical.
- MetricX differed by at most 0.06 per clip.
- The LLM judges are **not repeatable**: on the same clips, MQM went 72.4→69.0 and intent 0.36→0.42.
- So differences of a few MQM points, or a few hundredths of intent, are noise.

---

## 4. Research: per-module scaling

**Literature:** WiSE-FT, AdaMerging (ICLR 2024), LiNeS, DWiSE-FT. The evidence for per-layer coefficients comes from vision and multi-task merging, not speech.

**Adapter anatomy** (`adapter_anatomy.py`, relative change ‖ΔW‖/‖W‖):
- `text_linear` (the text head) changed the most: 34%.
- In the temporal transformer, the changes concentrate in the top layers (19–26) and in layer 0.
- Depformer layers changed only 3–4%, but the codebook-0/1 projections changed 14–38%.

**Plan:** keep ×0.65 everywhere, and set the text head or the depformer to ×0.40 or ×1.00. One extra arm scaled the top layers.

---

## 5. Incident: SSD limit and job cancellations

- Job 6976 was cancelled by root at 02:46. Later jobs were also killed.
- Cause: the SSD scratch quota is 500 GB per user, and we were at 503 GB.
- Fix: deleted 13 merged model exports. They are rebuildable from the adapters plus the base checkpoint. Usage is now about 463 GB.
- Since then we run on job **7238** (interiit-nodeset1-2), which has stayed up.
- The SSD folder is `chmod 700`, so other teams can't read our data.
- Rule: we don't create or cancel the shared team job. The user starts jobs with `gpu-attach --new`.

---

## 6. Per-part scaling round (validation, 1,053 clips)

| Run | What changed vs ×0.65 | Intent | Notes |
|---|---|---|---|
| ×0.65 | reference | 0.475 | – |
| ×0.65 seed 2 | same model, different seed | 0.462 | the seed-to-seed noise range |
| text040 | text head ×0.40 | 0.471 | – |
| text100 | text head ×1.00 | 0.486 | within noise |
| **dep040** | depformer ×0.40 | 0.456 | LAAL −0.15 s; UTMOS 3.844 |
| dep100 | depformer ×1.00 | 0.448 | worse |
| top040 | top layers ×0.40 | 0.384 | MetricX +0.93 (worse); LAAL −0.58 s |

**Verdict.** Nothing beats ×0.65 on intent beyond the seed noise. dep040 gives a cleaner audio and latency profile.

---

## 7. Audio-temperature test (validation)

The default generation config is temperature 0.8, text temperature 0.8, top_k 250. I added a `--temp-audio` flag to `fast_suite.py`.

| Run | Intent | Spoken MetricX ↓ | UTMOS | LAAL change |
|---|---|---|---|---|
| ×0.65 at 0.8 (default) | 0.475 | 7.79 | ~3.84 | – |
| ×0.65 at 0.7 | – | – | 3.869 | +0.17 s |
| ×0.65 at 0.6 | 0.466 | 7.58 | 3.916 | +0.23 s |

Lower audio temperature gives cleaner speech (fewer garbled words, so ASR-based MetricX improves) but slightly higher latency.

---

## 8. Combo: dep040 + audio temperature 0.6 (validation winner)

| Metric | ×0.65 at 0.8 | **dep040 at 0.6** |
|---|---|---|
| Intent | 0.475 | **0.477** |
| MetricX | ref | **−0.16** (better) |
| Spoken MetricX ↓ | 7.79 | **7.45** |
| LAAL | ref | −0.04 s |
| UTMOS | 3.84 | **3.933** |
| DNSMOS | – | 3.391 |

The two changes cancel each other's latency costs: dep040 lowers LAAL, temperature 0.6 raises it. The audio and translation gains add up. Chosen for the official test eval.

**Implementation:**
- An `LM_GEN_OVERRIDE.json` file (`{"temp": 0.6}`) sits next to the adapter.
- `evaluation.py: prepare_model_folder` applies it after rebuilding `config.json`.
- The eval checks the moshi loader log for `'temp': 0.6` and aborts if it isn't there.
- Merge notebook: `kaggle/merge_dep040.ipynb`. HF-upload folder: `hf_upload_dep040`. Nothing has been uploaded without approval.

---

## 9. Error analysis (×0.65, validation)

Full write-up: `error_analysis/findings.md`. Scripts: `dump_ea.py`, `stats.py`, `strength.py`.

- **The roles field fails in 43% of clips.** In 58% of failing clips it is the only failed field.
  - It is not truncation: the output-to-reference length ratio is 1.00.
  - Longer clips fail more often: 41% at 10–15 s, 50% at 15–25 s, 55% at 25 s and above.
- **Hand-read sample of 30 failures:**
  - ~47% misheard or rare words
  - ~27% real structure errors (agent and addressee swapped, passives, from/to)
  - ~13% pronouns (Hindi third-person pronouns carry no gender)
  - ~13% the judge being too strict
- **Names:** 69% exact match, 15% misspelled, 16% missing (base: 65 / 16 / 19).
- **Digit strings:** 58% exact match. About a third of the misses are just formatting ("16" vs "sixteen"). The rest are dropped, inserted or swapped digits.
- **Synthetic digit clips:** base 0.44 → ×0.65 0.65, then flat up to ×1.00.

**What it means:**
- The main remaining error, recognising rare vocabulary and names, can't be fixed by scaling. It needs more data or more epochs.
- The synthetic digit and name data was already in v9's training. A second epoch might give small gains.
- RL with an intent or entity reward targets the structure errors.

---

## 10. Current state: official test eval of dep040 at temperature 0.6 (running)

- Started 12-03 19:19 on job 7238.
- Run names: `v2xdep040ta060_2910825e`, then `v2xdep040ta060_cal_2910825e`.
- Logs: `$SSD/eval_xdep040ta060.log` and `$SSD/eval_par_xdep040ta060.log`.
- First launch aborted: my temperature check fired before the model had loaded. Fixed, then relaunched.
- Progress at 20:07: 556 of 1,998 clips generated. Scoring overlaps with generation.
- ETA: generation done around 22:00, results around 23:45 to 00:00.
- Results land in `~/eval_runs/v2xdep040ta060_cal_2910825e/consolidated_results.json`.
- **Next:** compare base vs v2 vs ×0.65 vs dep040@0.6 on the official numbers. If dep040 holds up, it becomes the submission candidate and the starting point for RL.

---

## 11. Open options (not approved)

- Check the digit-length mix in v9's training data.
- Train a second epoch on top of v9.
- Speed test with 8 shards for future evals.
- Build and pilot RL (GRPO/GSPO plan in section 1).
- A true batched Stage-A generator, to make evals faster.

---

## 12. Operating rules (team constraints)

**Secrets**
- Secrets are typed only at hidden prompts and held in process memory.
- They are never written to files, logs or command lines.
- Never read teammates' tokens.

**Compute**
- No compute on the login node. Everything runs on the GPU node via `srun --jobid=J --overlap`, with storage on `/mnt/localssd/$USER`.
- Respect the 500 GB SSD limit.
- Home quota is 80 GB, shared with teammates.

**Workflow**
- No human listening checks; everything is automated.
- Overlap and batch work only where it can't change results.
- No uploads or publishing without approval.
- Test-set evals only with an explicit go. Choose models on validation, then confirm on test.

**Statistics**
- The LLM judges are noisy (±0.03–0.06 intent, ±3 MQM). Use the seed run as the noise reference.
