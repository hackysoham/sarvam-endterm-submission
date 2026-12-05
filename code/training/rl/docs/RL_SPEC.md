# RL spec v2: GRPO on v9_best (Sarvam S2ST, Hindi→English, Hibiki-Zero-3B)

> **Amended by `RL_FINAL_EVAL.md` (2026-12-04):** private-repo hard checks, and the final test eval now uses the official `x065_eval_pipeline` (same as v9_best's numbers), main-run deadline T0 + 9:00. Where they disagree, `RL_FINAL_EVAL.md` wins.

> **Amended by §16 Safety additions (2026-12-04 18:25 IST):** Hub write/delete guard, write roots, disk guard, audio-vs-text timing check, reproducibility record.

Authoritative spec for the RL code. Companion files: `RL_RUNBOOK.md` (phases, time boxes, gates), `RL_PROMPT.md` (Claude Code session prompt). Background and rationale: project docs `claude/rl-plan-handoff.md`, `claude/eval-v10-vs-v9best.md`, `claude/silence-v9-analysis.md`.

Where this spec and the handoff differ, **this spec wins** (changes are marked ▲).

---

## 0. Goal, hardware, hard limits

- **Goal:** cut v9_best's latency towards base (median start ≈ 4.5 s, L3 lag ≤ 2.3 s, end offset ≤ 2.1 s; v9_best is 4.7 / 2.85 / 2.76) **without** losing chrF/MetricX, intent, entity recall, negation flips, UTMOS, or making noise-only hallucination worse.
- **Hardware:** 1 × H100 80 GB, 26 CPU cores, 227 GB RAM (read `nproc` / free memory at run time, don't hard-code). It is the **team's shared Slurm allocation** (joined with `~/bin/gpu-attach`, never `--new`). One GPU: generation, log-prob passes, training and evals run **sequentially** on it. Use the CPUs for reward scoring and data prep in parallel.
- **Workflow:** code is written locally (Windows laptop, no GPU) with Claude Code, packaged as `rl_job.zip` with `.sh` entry points, copied to the cluster and run there (RUNBOOK §1).
- **Wall clock:** everything RL (building + all compute + final eval) **target ≤ 12 h, hard cap 15 h**. Every long job takes a `--deadline` (absolute time) and stops cleanly at it, saving state.

---

## 1. Inputs (verified 2026-12-04)

| Input | Where | Notes |
|---|---|---|
| RL prompts | `D:\InterIIT\rl_8k_en_text_manifest.jsonl`: packed into `rl_job.zip` under `inputs/` (with `entities_v9.json` from `v9_bundle\v9_bundle\data\`), and uploaded to the results repo for reproducibility | 8,000 rows, all from the v9 **train** split. **0 overlap with val (1,095) and test (1,998)** (checked). 5,704 real / 2,296 synthetic. Mean 15.5 s, 34.4 h total. Fields used: `id`, `part_a.audio`, `part_a.duration`, `part_b.en_text`. `part_b.words` (Bulbul English timings) and `part_b.plan` (v9 silence plan) are **not** used for rewards. |
| Main manifest + Part A audio | HF dataset **`team2-2-59/sarvam-midterm-dataset`**, pinned to revision `d2d8f9ed6157fc824a93c227bed1e1160d3a2896` (the revision the 8k manifest records) | Find the main manifest file in the repo (list files; expected 40,732 rows with top-level `hi_words: [{w, start, end}]` and `sentences[].hi_text`; a local copy is `D:\InterIIT\manifest (1).jsonl`). Join on `id`. Download only the Part A WAVs needed (the 8k RL clips + the val suite) with `allow_patterns`, not the whole dataset. Read token = the team2-2-59 token (§14). |
| en_text→Hindi links | **not stored, must be built** | `code/cluster/build_align_map.py` generic mode: input rows `{id, hi_words: [str], tokens: en_text.split()}` → per-English-token list of Hindi indices (mBERT layer 8, mutual argmax + itermax pass). Same aligner as the v9 silence plans. |
| Entity references | `data/entities_v9.json["pairs"]` covers 4,392 / 8,000 | Run `code/cluster/tag_entities.py` for the remaining 3,608 (same normaliser). |
| Code | Reference copy of the previous training codebase: **`D:\InterIIT\v9_bundle\v9_bundle\code`** (local); the same bundle on the cluster = `$BUNDLE/code`. Read it first to see how SFT data, streams, losses, LoRA, merging, eval and logging were done. `v9_bundle/code/src/sarvam_lora_sft/` (`trainer.py`, `losses.py`, `modeling.py`, `stream_builder.py`, `silence_v9.py`, `tracking.py`, `token_cache.py`), `v9_bundle/code/cluster/fast_suite.py` | `fast_suite.BatchModel` = batched streaming generation with moshi `LMGen` (text pad ids 0 and 3, EOS handling, stop rules); `build_suite()` = val suite (200 stratified + 40 noise-only); `words_with_times()` = word timing convention. |
| Start weights | **v9_best = 65_dep40**: base + 0.65·Δv9 (v9 LoRA), depth-transformer delta × 0.4; eval tag `v9xdep040ta060` (audio temperature 0.6) | Locate on the cluster. If only adapters exist, merge, save, record the recipe + sha256 (G2). |
| Noise | same open-source noise library used for v10 (`NOISE_DIR`) | Only for prepending to Part A clips. |
| Val split | `data/val.jsonl` / `part_a_val.jsonl` (1,095) | Dev evals and selection. **Test set: only once, at the very end.** |

---

## 2. What is trained

- **New LoRA**, rank 16, alpha 32, dropout 0, on the **temporal transformer's** linear layers only (same module names the SFT LoRA used inside the temporal transformer). Depth transformer, embeddings, output heads, Mimi: **frozen**. Base = merged v9_best.
- **Reference policy** = same model with the RL adapter disabled (no second copy).
- **Generator weights:** after every optimiser step the generator must sample from the updated policy. Either (a) a second inference copy with the RL LoRA fused, refreshed after each step (≈ 6 GB copy), or (b) the training module itself with unfused LoRA. Pick whichever passes the parity test (§7) and is faster.

---

## 3. Rollouts

- **Per update:** draw 10 clips (1.25× oversample), G rollouts each (G = 4 by default; the probe may set 6, then draw 7 clips), all in **one batched generation** (B = clips × G rows, same clip repeated G times; rows differ through the RNG). Keep up to **8 groups that are not flat on every term** (dynamic sampling). If fewer than 6 survive, draw more clips.
- **Noise prepend (augmentation):** 25% of drawn clips get U(2, 4) s of library noise prepended, RMS = speech RMS − U(10, 25) dB. Shift every Hindi time for that clip by the prepend length. Log the noise file + offset per rollout (G2 manifest).
- **Sampling settings = v9_best deployment settings:** audio temperature 0.6; `temp_text`, `top_k`, `top_k_text` exactly as in the `v9xdep040ta060` eval run (read from that run's config / `lm_gen_config`). The probe may raise `temp_text` by 0.1–0.2 (§8).
- **Record per rollout:** for every generation step: the input Mimi codes fed, the full sampled token tensor from `LMGen.step` (text + all audio codebooks), the step index; text pieces with their frame (as `fast_suite`); stop reason; noise offset; seed.
- **Word times:** text-stream frame × 0.08 + 0.0248 s, built exactly like `fast_suite.words_with_times()`. No ASR anywhere in the loop.
- **Stop rules:** the same as `fast_suite` (model_finished after EOS, silent after input end, max tail).

---

## 4. Reward

### 4a. Per-clip precompute (data prep, once)

1. `hi_words` (+ prepend shift when augmented).
2. **Pause units:** split `hi_words` at gaps ≥ 0.35 s; merge units shorter than 4 words into the previous one (or the next for the first); split units longer than 15 words at the last clause boundary (Hindi conjunction or finite auxiliary: और, लेकिन, पर, क्योंकि, तो, कि, जो, है, हैं, था, थी, थे, गया, गई, दिया, लिया) before word 15, else at the middle.
3. **Checkpoints:** τ_k = end of unit k + 1.0 s; plus a **final** checkpoint at the end of the rollout.
4. **Links** (`build_align_map.py`) → **deadlines** per en_text token: `silence_v9.deadlines(tokens, links, hi_ends, lookahead=1, margin_s=0.25)`.
5. **Hindi negation count per unit** with the `count_negations.py` rules (exclude tag ना, क्यों न, नहीं तो, न केवल, यू नो). Also store per-clip `has_negation`.
6. **Entity references** (normalised) with their en_text token index → entity deadline = that token's deadline.

### 4b. Terms

All English text is normalised like the eval's `norm()` (lowercase, punctuation stripped, numbers through the shared number normaliser). ▲ **Reference for R1 and R4 = en_text only** (team decision 2026-12-04).

| Term | When | Definition |
|---|---|---|
| **R1 available prefix** | every τ_k | chrF_β (character n-gram F, via sacrebleu `CHRF(beta=β)`) between the hypothesis words that **start ≤ τ_k** and the en_text tokens with **deadline ≤ τ_k**. If no token is due yet, R1 has no value at that checkpoint (skip, do not score 0). Default β = 1; the probe compares β = 2 (§8). Divide R1's weight by the clip's number of checkpoints. |
| **R2 negation** ▲ (alignment-free) | at τ_{k+1} for every unit k that contains a Hindi negation, and at final | N_hi(k) = Hindi negations in units 1..k; N_en(τ) = English negation tokens emitted by τ (I3 lexicon with its exclusions: "…or not" tags, names such as "not set"). Score = −\|N_en(τ_{k+1}) − N_hi(k)\|; final = −\|N_en(total) − N_hi(total)\|. Clips without Hindi negation get only the final term (catches **added** negations). Rationale: no aligner in the loop on one GPU; the one-checkpoint grace absorbs normal lag. |
| **R3 entities** | at τ_{k+1} for units whose entities are due by τ_k, and at final | Recall of reference entities (deadline ≤ τ_k) found in the hypothesis prefix emitted by τ_{k+1}; final = recall over all reference entities. Shared normaliser: number words ↔ digits, commas, k / lakh / crore, digit strings, dates. Skip clips without entities. |
| **R4 final anchor** | final | chrF++ (sacrebleu `CHRF(word_order=2)`) of the full hypothesis vs **en_text**, scaled to [0, 1]. |
| **R5 end** | final | −min(8, max(0, end of last English word − (end of last Hindi word + 2.0 s))). **Quality gate (HPO-style):** if R4 < q_thres, R5 := −8 (worst). q_thres comes from the probe (§8). |
| **Pre-speech** | first checkpoint | −1 per English word starting before the first Hindi word starts (no tolerance; uses shifted times on noise-prepended clips). |
| **Guards** (raw, added **after** normalisation, at final) | final | length ratio (hyp words / en_text words) < 0.8 or > 1.3 → −2.0; repetition (any word 3-gram occurring ≥ 3 times that does not occur in en_text) → −2.0; filler (um, uh, hmm, "you know" not present in en_text, > 2 occurrences) → −1.0; **pause guard** −0.5 per gap > 3 s between consecutive English words that starts before the last Hindi word ends (cap −1.5). |

### 4c. Default weights (the probe finalises them)

R1 1.0, R2 1.0, R3 0.5, R4 0.5, R5 0.3, pre-speech 0.5. Target advantage shares ≈ R1 35%, R2 25%, R3 20%, R4 15%, R5 5%; log `adv_share/*` every update.

---

## 5. Advantages (critic-free GRPO + Dr. GRPO normalisation + Hibiki-Zero credit)

1. **Group baseline:** for each term and checkpoint, subtract the mean over the G rollouts of that clip (only over rollouts where the term has a value).
2. **Scale:** divide each term by its **batch** std of the centred values (this update's batch), with floors: R1 0.02, R2 0.1, R3 0.05, R4 0.01, R5 0.1, pre-speech 0.5. **Never the group std.**
3. **Combine:** c(k, i) = Σ_term w_term · z(k, term, i). Add guards to the final checkpoint after this step.
4. **Credit assignment:** a token sampled at generation step s (time t_s = s × 0.08 + 0.0248 s, shifted consistently with word times) gets **A_s = Σ over checkpoints with τ_k ≥ t_s of c(k, i)**; the final checkpoint always counts.
5. **Index by sampling step**, not by output-aligned frame. Read `lm.delays`: audio codebooks with a delay d are sampled d steps after the text token of the same output frame, so indexing by sampling step gives them the advantage of the step where the decision was made (this is the "A[t−2]" rule; verify against the delays and write a unit test).
6. **Text pads (ids 0 and 3) are actions** and get the advantage like words. Input (Hindi) tokens: no loss.

---

## 6. Loss and optimiser

Per action token:

```
r_t   = exp(logπ_θ(a_t) − logπ_old(a_t))
ℓ_t   = −w_t · min(r_t·A_t, clip(r_t, 1−0.2, 1+0.28)·A_t)      # DAPO clip-higher
        and, when A_t < 0, also cap r_t at 3                       # dual clip
L_PG  = (1/C) · Σ_rollouts Σ_t ℓ_t                                 # Dr. GRPO: fixed C
L     = L_PG + β_audio · mean_{audio tokens} KL_k3
KL_k3 = ρ − log ρ − 1,  ρ = π_ref(a_t)/π_θ(a_t)                    # per sampled audio token
```

- **C** = 32 rollouts × 250 steps (fixed for the whole run; do not change it when G changes).
- **Token weights w_t** (as SFT): text 1; semantic audio 100/115; each acoustic level 1/115; ▲ **text pads 1.0** (SFT used 0.5).
- **β:** text 0, audio 0.02 (milestone audio checks may move it to 0.01–0.05).
- **Old log-probs:** recompute with the **trainer's teacher-forced forward (no grad)** on the recorded tokens, never from the generator. ρ uses a second no-grad pass with the adapter disabled.
- **Sampling-consistent log-probs:** apply the rollout's temperature and top-k before log-softmax (logits / T, mask everything outside the top-k, then log-softmax). Assert that every sampled token is inside its top-k.
- **Passes:** 1 per rollout batch (default). Gradient accumulation over micro-batches = one optimiser step, so r_t = 1. 2 passes only if the tiny run shows clip fraction < 0.05 and KL stable.
- **Optimiser:** AdamW, betas (0.9, 0.999), weight decay 0, 10-update linear warm-up then constant LR, grad-norm clip 1.0, bf16, gradient checkpointing.
- **No entropy bonus.**

---

## 7. Mandatory tests before any probe or training (gate)

Code is written on a laptop **without a GPU**. So tests come in two layers:

**Local (CPU, Claude Code runs them before every shipment):** L1 reward unit tests (= P4); L2 advantage + credit assignment on synthetic rollouts (group baseline, batch std, floors, sampling-step indexing with fake `delays`); L3 loss maths on a tiny fake model (clip, dual clip, KL k3, fixed C, token weights; ratio = 1 on pass 1); L4 prep on 50 real manifest rows (units, checkpoints, deadlines non-decreasing, negation counts, noise shift), with the aligner mocked; L5 `bash -n` + shellcheck on every `.sh`, LF line endings.

**Cluster (GPU, inside the smoke job; each prints a `PASS:`/`FAIL:` line and writes `tests/<name>.json`):**

| Test | Pass criterion |
|---|---|
| **P1 merge reproduction** | Merged v9_best, greedy, 20 val clips: text identical to a v9_best greedy reference run (same code path), timings identical. With deployment sampling on 50 val clips: chrF and start/end offsets within noise of the v9_best eval. |
| **P2 log-prob parity** | 4 sampled rollouts: trainer teacher-forced log-probs vs log-probs captured inside the generator (test-only hook): mean \|Δ\| < 0.02 nats on text, < 0.05 on audio; greedy rollout argmax agreement ≥ 99%. Covers delays, pads, EOS, the noise-prepend shift. |
| **P3 zero update** | LR = 0, one full update: weights unchanged, ratio = 1.000 everywhere, KL = 0, loss finite. |
| **P4 reward unit tests** | Hand-built cases: on-time vs late output; dropped negation; added negation; truncated output (length guard + gated R5); entity number forms (25,000 = 25k); noise-prepended clip with speech during the noise (pre-speech); empty prefix at early checkpoints; flat group → dropped. |
| **P5 timing** | Seconds per update split into generation / old-logprob / ref-logprob / backward / reward. Used to size the runs (RUNBOOK §4). |

---

## 8. Probe (no training; writes `probe_decisions.json` automatically)

200 RL clips, stratified by real/synthetic, duration tercile and negation; 8 rollouts each + 1 greedy, current settings. Score all terms, plus eval-style metrics per rollout (start, end offset, L3-style lag from deadlines, chrF++ vs en_text, entity recall, negation count error, length ratio, long pauses).

Decision rules (applied by the script, values written to `probe_decisions.json` with the evidence):

| Decision | Rule |
|---|---|
| G | If > 70% of negated clips' groups are flat on R2 → G = 6 (7 clips/update), else 4. |
| temp_text | If > 50% of groups are flat on R1 → +0.1 and re-probe 50 clips; if still > 50% → +0.2 (max). |
| R1 β | For β ∈ {1, 2}: mean within-group Spearman(Σ R1, start offset) and (Σ R1, end offset). Pick the β with the more negative mean, provided its within-group Spearman with R4 is ≥ 0. |
| q_thres (gate) | 20th percentile of R4 over all probe rollouts. |
| Weights | Grid R1 {0.5, 1, 1.5} × R2 {0.5, 1, 2} × R3 {0.25, 0.5, 1} × R4 {0.25, 0.5, 1} × R5 {0.15, 0.3, 0.6}. For each, pick the top-reward rollout per group (best-of-8) and score it. Feasible = chrF++ ≥ greedy − 0.5, negation errors ≤ greedy, entity recall ≥ greedy − 0.01. Among feasible, minimise mean end offset + 0.5 · mean max(0, start − 4.5). Tie → closest to the target advantage shares. |
| Go / no-go | If no feasible weight set beats greedy on that latency objective, **stop and report**: RL has nothing to learn at these settings. |
| Exploration | Among clips with greedy start > 6 s, share with ≥ 1 rollout starting ≥ 1 s earlier. If < 50%: report, and apply the temp_text rule once more if not already at +0.2. |

Also report: zero-variance fraction per term, best-of-8 vs greedy on every metric, rollout start-time spread.

---

## 9. Training runs

- **LR sweep:** LR ∈ {3e-6, 1e-5}, 25 updates each, from the same start and the same clip order. Mini dev eval at update 25 (val 100 clips, text metrics + timing, no UTMOS). Pick by the selection rule (§11). If both trip an abort criterion, use 1e-6. **The winner continues as the main run** (no restart).
- **Main run:** continue until the main-run deadline (RUNBOOK §3). Save the adapter + optimiser + RNG + data cursor every 25 updates (resumable). Dev eval = `fast_suite` val suite (200 + 40 noise-only) every 50 updates (every 25 if time allows), extended with: negation count error / flip rate (Hindi-side), entity recall (shared normaliser), pause-guard count, long pauses/min, length ratio, UTMOS.
- **Clip order:** shuffle with a fixed seed; no clip repeats within the run unless the 8k are exhausted.

---

## 10. Abort / rollback

Checked every update (train metrics) and at every dev eval:

- audio KL (mean per audio token) > 0.1; entropy (text) falls > 30% from update 0; pad share moves > 15 points from update 0; clip fraction > 0.3 (2-pass only);
- dev: UTMOS −0.10, chrF++ −1.0, negation flips +0.03, entity recall −0.02, long pauses/min +0.5, length ratio < 0.92, noise-only clips with words +3 (all vs v9_best on the same val suite).

On a trip: roll back to the last good checkpoint, halve the LR, continue. Second trip: stop training and go to selection with the checkpoints you have.

---

## 11. Selection and final evaluation

- **Selection rule (val only):** feasible = chrF++ ≥ v9_best − 0.5, flips ≤ v9_best, entity recall ≥ v9_best − 0.01, UTMOS ≥ v9_best − 0.05, noise-only hallucinations ≤ v9_best. Among feasible checkpoints: lowest mean L3-style lag (tie → lowest end offset).
- Then **scale the RL LoRA** s ∈ {0.5, 0.75, 1.0} on the chosen checkpoint, then text temperature ±0.1 at the best s: 5 val evals, same rule.
- **Final:** the existing `eval_job` on the test set **once** for the RL pick, using the split plan (H100 Stage A ≈ 50 min, then the T4 workers score; see `H100_INSTRUCTIONS.md`). v9_best's test results already exist (`per_record_results_65_dep40.jsonl`). Re-run base in calibrated mode if there's time. Report before/after base → v9_best → RL.
- If no RL checkpoint is feasible, **submit v9_best** and report the RL attempt.

---

## 12. Logging

Reuse `tracking.Tracker` (project `sarvam-s2st-lora`, `group: rl`, `run_name: rl_grpo_v1`, wandb offline on the cluster then `wandb sync`; scalars only; `global_step` = update index).

- `logs/rl_train.jsonl` per update: reward/* (raw means per term), adv_share/*, zero_var_frac/*, groups_kept, policy/kl_audio, entropy_text, entropy_audio, clip_frac, ratio_mean, grad_norm, lr, rollout/first_word_s, end_offset_s, pad_frac, len_ratio, long_pauses, gate_frac (share of rollouts gated), perf/{gen_s, oldlp_s, reflp_s, bwd_s, reward_s}.
- `logs/rl_dev.jsonl` per dev eval: chrf, metricx (if run), flip_rate, neg_count_err, entity_recall, first_word_s, end_offset_s, l3_s, laal_s, long_pauses_per_min, len_ratio, noise_only_with_words, utmos.
- Trade-off plot (latency vs quality across checkpoints) as PNG via `log_image`. 20 rollout samples per dev eval as JSONL + 4 WAVs on disk.

---

## 13. Compliance (G2) outputs

All of these are also stored in the results repo (§14).

- `rl/prompt_manifest.jsonl`: every prompt used (Part A id, noise file + offset + level, reference = en_text, update index).
- `TRAINING.md` RL section: method, all hyperparameters, `probe_decisions.json`, seeds, commit hash, start-weights recipe + sha256, **"RL uses no Bulbul target audio; no rejection-sampling SFT"**, before/after scores.
- Fixed seeds everywhere; config files committed; a single `rl/run_all.sh` that reproduces prep → probe → train → select.

---

## 14. Hugging Face accounts, tokens and the results repo

### Accounts
| Account | Use | Variable in `~/.rl_secrets` |
|---|---|---|
| `team2-2-59` | **read** the main manifest and Part A audio (`team2-2-59/sarvam-midterm-dataset`) | `HF_TOKEN_MAIN` |
| `namang34` | **create and write** the results repo | `HF_TOKEN_RESULTS` |

### Tokens: typed by the user on the cluster, never seen by the agent
- Same pattern as the eval job's `save_secrets.sh` / `~/.eval_secrets`. The job ships `scripts/save_rl_secrets.sh`, which the **user** runs on the cluster login node. It prompts with hidden input (`read -rs`) and writes `~/.rl_secrets` (mode 600):
  ```bash
  export HF_TOKEN_MAIN='…'      # team2-2-59: read the dataset
  export HF_TOKEN_RESULTS='…'   # namang34: create + write the results repo
  ```
- `scripts/env.sh` sources `~/.rl_secrets`, **unsets any global `HF_TOKEN`** and sets `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`, so a teammate's cached login can't be picked up. Code passes each token **explicitly** (`token=`) per call. No `huggingface-cli login`.
- The setup step verifies both with `HfApi(token=…).whoami()` and prints **only the usernames** (must be `team2-2-59` and `namang34`).
- Never print, log, commit, upload or send a token to wandb. Before every upload, scan the staged files for `hf_` and abort that upload if found. Claude Code (local) never needs the tokens.
- **The repo must stay private:** the PS forbids redistributing the checkpoint, and the repo holds merged weights.
- The final test eval (existing `eval_job`) can read the final weights from this repo: `MODEL_REPO=namang34/sarvam-s2st-rl`, `MODEL_WEIGHT_FILE=weights/final/model.safetensors`, `HF_TOKEN_MODEL` = the namang34 token (entered in `save_secrets.sh` prompt 4).

### Results repo
- Create **`namang34/sarvam-s2st-rl`** as a **private model repo** (`create_repo(..., private=True, exist_ok=True)`). Do not make it public; the user decides that later.
- Upload in the background (`upload_folder(..., run_as_future=True)` or a separate process) so the GPU never waits. Retry on failure; a failed upload never stops training.

The exact upload schedule is RUNBOOK §6; the When column below is indicative.

| Path in repo | Contents | When |
|---|---|---|
| `README.md` | what the repo is, start-weights recipe + sha256, commit hash, links to every phase's results, the final before/after table | created at Phase A, updated at every phase |
| `inputs/` | `rl_8k_en_text_manifest.jsonl`, the main-manifest revision used, `entities` used, `noise_index.json` (noise file names + license source, not the audio) | Phase B |
| `data/` | `rl_clips.jsonl` (prepped reward data: units, checkpoints, deadlines, links, negation counts, entities), `links.jsonl`, prep report | Phase B |
| `configs/` | every config + `probe_decisions.json` | when written |
| `tests/` | P1–P5 results (JSON + short text summary) | Phase A/C |
| `probe/` | `probe_report.json`, `probe_decisions.json`, per-rollout scores | Phase D |
| `runs/<run>/adapters/step_XXXX/` | RL LoRA adapter safetensors + optimiser state + RNG + data cursor | every 25 updates |
| `runs/<run>/logs/` | `rl_train.jsonl`, `rl_dev.jsonl`, plots, 20 rollout samples JSONL + 4 WAVs per dev eval | after every dev eval |
| `eval/val/` | every val eval (per-record JSONL + summary) incl. selection (LoRA scale, temperature) | Phases E–G |
| `eval/test/` | final full-pipeline per-record results for base, v9_best, RL pick + summary table | Phase H |
| `weights/start/` | v9_best merged safetensors (once) | Phase A |
| `weights/final/` | selected RL adapter **and** merged final safetensors + sha256 | Phase G/H |
| `TRAINING_RL.md`, `prompt_manifest.jsonl`, `STATUS.md`, `wandb/` (offline run dir) | G2 documentation and logs | updated every phase, final at the end |

Do **not** upload: tokens, `~/.rl_secrets`, Part A audio (it already lives in the dataset repo), full rollout dumps (too big; keep them on the cluster disk).

---

## 15. Not allowed / out of scope

- No Bulbul audio pairs and no SFT on the model's own audio. No test-set use before §11's final run. No noise-only clips as prompts (only noise **prepended** to Part A clips). No changes to the depth transformer, Mimi or tokenizer. No MetricX or LLM judges inside the reward loop (eval only).

---

## 16. Safety additions (amendment, 2026-12-04 18:25 IST)

Each item has a local test in `tests/test_safety_l9_l13.py`.

1. **Hub (L9).** All Hub access goes through `rl/hub.py`: `GuardedApi` (allow-list proxy over `HfApi`) and `download()`. Writes (`create_repo`, `upload_file`, `upload_folder`, `create_commit`) are allowed only to `namang34/sarvam-s2st-rl` (hard-coded), only with `HF_TOKEN_RESULTS`, repo_type model, `create_repo` only with `private=True`. Every `delete*` method, `update_repo_*`, `move_repo` and any method not on the list are refused for every repo. The code never calls `delete_repo` / `delete_file` / `delete_folder`. `team2-2-59/sarvam-midterm-dataset` is read-only: reads must name the pinned 40-hex `MAIN_REVISION`; downloads only via `hub.download()` at that revision. No other module constructs `HfApi` or calls `hf_hub_download` (vendor code only reads public models).
2. **Write roots (L10).** Nothing is written, moved or deleted outside `$RL_ROOT` (inside `$HOME`), `$RL_SCRATCH` (= `/mnt/localssd/$USER/rl`, enforced by `env.sh`) and the HF cache (`$HF_HOME`, inside the scratch). Python writes go through `rl.safety.prepare_write` / `check_write`; shell writes target only `$RL_ROOT` / `$RL_SCRATCH` paths (`in_roots` guard; static check over `scripts/*.sh`). The only exception is `~/.rl_secrets`, written by `save_rl_secrets.sh` (§14). v9_best's weights, the base checkpoint, the team's Part A copy and all earlier `eval_runs` are read-only inputs: they are read, hard-linked from or symlinked to, never written through (an existing link in our folders is unlinked before any write). For the final eval this means `out_root`, `models_dir` and the logs of the official pipeline point into `$RL_SCRATCH/eval_runs` / `$RL_SCRATCH/eval_models`, and results are copied to `$RL_ROOT/eval/test/`, not `~/eval_runs`.
3. **Disk guard (L11).** Before writing any weights: free space at the destination (quota-aware in `$HOME`) must exceed the size + 5 GB margin; at most **2 merged-weight copies** (≥ 1 GB `*.safetensors`, hard links counted once) in `$RL_ROOT`; otherwise stop with a `DISK GUARD:` message and write nothing. Wired into the v9_best merge, the home copy in `01_prep.sh`, the Part A download, and every later weight export (`04_final_weights.sh`, RL checkpoints).
4. **Audio-timing check (L12).** `dev_eval.py` and `select.py` report, next to the text-stream timings (`first_word_s`, `end_offset_s`), the audio timings from fast_suite's per-frame RMS (`rl.timing.audio_offsets`: first / last frame above `SPEECH_RMS` = 1e-3, chunk k playing at k·0.08 + 0.0248 s). A checkpoint whose audio end offset improves (vs v9_best, same clips) by less than half its text end-offset improvement is **flagged**; among otherwise feasible candidates `select.py` prefers checkpoints where both agree (`rl.timing.preference_key`).
5. **Reproducibility (L13).** `TRAINING_RL.md` (and the repo README) state that RL sampling is not bit-reproducible on GPU, and record seeds, configs and the code hash / commit for re-runs. Every job writes `logs/provenance_<job>.json` (seeds, `rl.env` without secrets, code sha256, git commit if any, zip sha256 if given, torch / moshi / CUDA / GPU, determinism flags).
