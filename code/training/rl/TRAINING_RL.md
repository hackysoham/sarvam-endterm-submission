# RL stage (GRPO-style) for the streaming Hindi→English S2ST model

**Start:** v9_best: base + 0.65·Δv9, with depth ×0.4 and audio temperature 0.6.
- Eval tag `v9xdep040ta060`.
- Weights: `namang34/sarvam-hibiki-v9-lora-dep040-ta060@319c5bd1:merged/model.safetensors`, sha256 `98ca69de…`.

**Goal:** lower latency without losing quality.

## Reproducibility

**RL sampling is not bit-reproducible on GPU.** Several things vary between runs:
- batched sampling with CUDA graphs;
- bf16 matmuls;
- the order of atomics in attention and reductions.

Because of this, re-running the same seeds and configs gives statistically equivalent runs, not identical ones. The pipeline itself is deterministic given the same sampled tokens: rewards, advantages and the loss are computed on the CPU from the recorded tokens.

**What a re-run needs:**
- **Code:** the code sha256 and package versions in `logs/provenance_<job>.json`. Each job records it at start, covering `rl/`, `scripts/`, `vendor/` and `configs/rl.env`.
- **Seeds:** `SEED=20261204` (`configs/rl.env`).
  - Clip order: the `ClipOrder` permutation `rng([SEED, epoch])`.
  - Generation seed per update: `SEED·100003 + update`.
  - Noise: `rng([SEED, update])`.
  - Probe: `rng([SEED, 77])`.
  - Dev suite: seed `1234 + batch offset`, as in fast_suite.
- **Configs:** `configs/rl.env`, `configs/probe_decisions.json` (decisions + evidence), each run's `$RL_SCRATCH/runs/<run>/config.json`, `configs/sweep_pick.json`, `configs/selection*.json` and `configs/final_weights.json` (sha256 + exact `lm_gen_config`).
- **Commit:** the `namang34/sarvam-s2st-rl` commit holding this file. All of the above are uploaded there.
- **Order of scripts:** `scripts/setup_env.sh` → `01_prep.sh` → `02_smoke.sh` → `03_full.sh` → `04_final_weights.sh` → `05_final_eval.sh`.

## Method

**Policy and data:**
- **Policy:** a new LoRA (rank 16, alpha 32, dropout 0) on the 112 linear layers of the temporal transformer. The depth transformer, embeddings, heads and Mimi are frozen.
- **Reference policy:** the same model with the adapter off, computed in identical numerics (a ghost adapter ×0).
- **Data:** 7,998 Part A prompts from the v9 train split. There is no overlap with val or test.
  - The reference for rewards is `en_text` only.
  - RL uses no Bulbul target audio, no rejection-sampling SFT and no SFT on the model's own audio.
- **Noise augmentation:** 25% of clips get 2–4 s of noise prepended, 10–25 dB below the speech RMS. All Hindi times are shifted to match.

**Rollouts:**
- 10 clips × G=4 rows in one batched LMGen generation, using the deployment sampling of v9_best (temp 0.6, temp_text 0.8, top_k 250/250) or the probe's temp_text.
- Up to 8 groups that are not flat on every term are kept.

**Rewards:** computed per checkpoint τ_k (end of a Hindi pause unit + 1 s) plus a final checkpoint.

| Term | What it scores |
|---|---|
| R1 | chrF of the available prefix |
| R2 | negation counts |
| R3 | entities |
| R4 | final chrF++ |
| R5 | end offset, gated by quality |
| pre-speech | English emitted before the first Hindi word |
| guards | length, repetition, filler, pause |

**Advantages:**
- Group baseline per term and checkpoint, then the batch std with floors.
- Weighted sum; credit to each token sampled at step s from all checkpoints with τ ≥ t_s, using sampling-step indexing.

**Loss:**
- DAPO clip (0.2 / 0.28) with a dual clip of 3.
- Dr. GRPO fixed C = 32·250.
- Token weights: text 1, semantic 100/115, acoustic 1/115.
- Audio KL k3 with β = 0.02.
- AdamW, 10-update warm-up, grad clip 1.0, bf16, gradient checkpointing, 1 pass per batch.

**Gates and runs:**
- **Gates:** P1 merge reproduction; P2 log-prob parity; P3 zero update; P4 reward cases; P5 timing; lora_reach. Results are in `tests/`.
- **Probe:** decides G, temp_text, β of R1, q_thres, the weights and go/no-go (`configs/probe_decisions.json`).
- **LR sweep:** 3e-6 vs 1e-5 for 25 updates; the winner continues as the main run.
- **Main run:** dev eval every 50 updates on the frozen val suite, with abort and rollback rules (SPEC 10).

**Selection (val only):**
- **Feasible:** chrF++ ≥ v9_best − 0.5; flips ≤ v9_best; entity recall ≥ v9_best − 0.01; UTMOS ≥ v9_best − 0.05; noise-only hallucinations ≤ v9_best.
- **Among feasible:** lowest L3-style lag, then lowest end offset.
- **Audio timing:** audio-based start and end offsets (per-frame RMS) are reported next to the text timings. A checkpoint is flagged when its audio end-offset gain is < 0.5 × its text gain, and checkpoints where the two agree are preferred.
- **Variants:** LoRA scale s ∈ {0.5, 0.75, 1.0}, then temp_text ±0.1.

**Final evaluation:**
- The official pipeline on the 1,998 test clips (sha 2910825e), with 6 Stage A shards and a calibrated rebuild at 0.0248 s, scored by run_eval. The test set is used once.
- A pipeline smoke first: v9_best must reproduce its official text on the first clip of each shard.
- Comparison: `eval/test/final_comparison.md`, covering base → v9_best → RL.

## Results

Filled in from `logs/rl_train_*.jsonl`, `logs/rl_dev.jsonl`, `configs/selection.json` and `eval/test/final_comparison.md`.
