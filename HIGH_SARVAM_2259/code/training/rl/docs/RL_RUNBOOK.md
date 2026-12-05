# RL runbook v2: local coding → cluster jobs

> **Amended by `RL_FINAL_EVAL.md` (2026-12-04):** private-repo hard checks, and the final test eval now uses the official `x065_eval_pipeline` (same as v9_best's numbers), main-run deadline T0 + 9:00. Where they disagree, `RL_FINAL_EVAL.md` wins.

Companion to `RL_SPEC.md` (what to build) and `RL_PROMPT.md` (Claude Code session prompt). Cluster conventions follow the existing eval job (`H100_INSTRUCTIONS.md`, `JOB_SPEC.md`).

**Clock T0 = start of the local Claude Code session. Target: everything done by T0 + 12:00. Hard cap: T0 + 15:00.** Every long job takes `--deadline <absolute time>` (or `DEADLINE=` env) and stops cleanly, state saved, at it.

---

## 1. How the work moves

```
Laptop (Claude Code, no GPU)                    Cluster (login node: interiit; GPU via ~/bin/gpu-attach)
D:\InterIIT\RL\rl_job\  ──zip──►  scp rl_job.zip interiit:~/  ──►  ~/rl_job/  run in tmux → gpu-attach → bash scripts/<job>.sh
      ▲                                                                   │
      └──────── logs/*.log (scp back, or paste the summary block) ◄───────┘   results → namang34/sarvam-s2st-rl (private)
```

- **Code is shipped 3 times** (§3). Claude Code writes the code and the `.sh` files, runs the local CPU tests (SPEC §7 L1–L5), builds `rl_job.zip`, and tells the user the exact commands to run.
- **All `.sh` files:** LF line endings (`.gitattributes: *.sh text eol=lf`), `set -euo pipefail`, run from `~/rl_job`, log to `logs/<job>_<time>.log` with `tee`, **resumable** (re-running the same command skips finished work), print a final **summary block** (`== SUMMARY ==` … `== END ==`) with every PASS/FAIL line and key numbers. The user pastes only that block back.
- **Config:** `configs/rl.env` (no secrets): `RL_ROOT`, `MAIN_REPO=team2-2-59/sarvam-midterm-dataset`, `MAIN_REVISION=d2d8f9ed6157fc824a93c227bed1e1160d3a2896`, `RESULTS_REPO=namang34/sarvam-s2st-rl`, `V9_BEST_*` (where the start weights come from + merge recipe), `NOISE_DIR`, `VENV`, `DEADLINE_*`.
- **Secrets:** `bash scripts/save_rl_secrets.sh` on the login node, run by the user (hidden input) → `~/.rl_secrets` (SPEC §14).
- **Environment:** reuse the existing venv that ran v9 training / `fast_suite` (moshi 0.2.13, torch 2.7.1) if it imports cleanly. `scripts/setup_env.sh` only adds what is missing (sacrebleu, scipy) and must run **on the GPU node** (the login node has ~2 GB RAM).
- **Disk:** heavy scratch (rollout dumps, wav cache) in `/mnt/localssd/<user>/rl/` (local to the GPU node, may be wiped). Everything that matters is copied to `~/rl_job/` **and** uploaded to the results repo. Home quota is shared (90 GB): no more than 2 merged weight copies in `~`.

### Cluster operating rules (from the eval job)
1. tmux on the **login node**, `~/bin/gpu-attach` **inside** it; detach with `Ctrl-b d`. Unique session name (`rl-dhana`). Note `hostname`.
2. **Never** `gpu-attach --new`. The H100 is the team's shared allocation: **agree a ~10 h GPU window with the team before Ship 3.**
3. scp only through `interiit` (not `interiit-gpu`).
4. If a job stops: re-run **the same command**; it resumes.

---

## 2. Entry points inside `rl_job.zip`

| Script | What | GPU time |
|---|---|---|
| `scripts/save_rl_secrets.sh` | user types both HF tokens (hidden) → `~/.rl_secrets` | — |
| `scripts/setup_env.sh` | check / extend venv; prints `setup OK` | 5–15 min |
| `scripts/01_prep.sh` | verify tokens (usernames only) → create private results repo → download main manifest + Part A WAVs (8k + val suite) → merge / locate v9_best (recipe + sha256) → mBERT links → `rl_clips.jsonl` → **P1** → upload | ≈ 45 min |
| `scripts/02_smoke.sh` | **P2, P3, P5** on GPU + P4 again + mini probe (20 clips × 4) + 3-update mini training run (LR 3e-6) + 20-clip mini dev eval; summary block with timings and `t_update` | ≈ 35–45 min |
| `scripts/03_full.sh` | chain with gates: **probe → LR sweep → main run → selection**, deadlines from `configs/rl.env`, automatic fallbacks (§5) | ≈ 6–6.5 h |
| `scripts/04_final_weights.sh` | merge the selected adapter (+ chosen scale) into full weights, sha256, upload `weights/final/`, write `TRAINING_RL.md`, print the `eval_job` settings for the final test run | ≈ 15 min |
| `scripts/status.sh` | prints `STATUS.md`, last log lines, GPU state; safe to run any time | — |

Then the **final test eval** uses the existing `eval_job` split plan with `MODEL_REPO=namang34/sarvam-s2st-rl`, `MODEL_WEIGHT_FILE=weights/final/model.safetensors`, a new `RUN_NAME` (e.g. `rl_final`): H100 Stage A ≈ 50 min, T4 workers score afterwards.

---

## 3. Timeline (T0 = start of local coding)

| Window | Laptop (Claude Code) | Cluster | Gate |
|---|---|---|---|
| 0:00–1:00 | Read spec, runbook, `v9_bundle\v9_bundle\code`; write **Ship 1** (`rl.env`, secrets, setup, `01_prep.sh`, `prep.py`, `hub.py`, P1) + L4/L5 tests → `rl_job.zip` v1 | user: scp, `save_rl_secrets.sh`, `setup_env.sh` | local tests green |
| 1:00–1:45 | write rollout / logprob / reward / advantage / loss / train + L1–L3 | **`01_prep.sh`** | `P1: PASS`, usernames OK, prep report OK |
| 1:45–3:00 | finish **Ship 2** (`02_smoke.sh`) | idle (or base calibrated eval if the team wants it) | local tests green |
| 3:00–3:45 | write probe / dev_eval / select / `03_full.sh` while smoke runs | **`02_smoke.sh`** | `P2/P3/P4/P5: PASS` |
| 3:45–4:30 | fix whatever smoke found (**one** fix round budgeted); re-run only the failed part | re-run `02_smoke.sh` if needed | all PASS |
| 4:30 | **Ship 3** | **`03_full.sh`** starts | — |
| 4:30–5:30 | — | probe (200 clips × 8 + greedy) | go/no-go |
| 5:30–6:45 | — | LR sweep (3e-6, 1e-5 × 25 updates + mini dev evals) | winner, no abort |
| 6:45–10:00 | — | main run (deadline T0 + 10:00), dev eval every 50 updates | rollback rules |
| 10:00–10:45 | — | selection (5 val evals) → **`04_final_weights.sh`** | feasible pick, else v9_best |
| 10:45–11:35 | — | final test Stage A via `eval_job` (split plan) | — |
| 11:35–12:00 | buffer | T4 workers score (off the H100; may finish after 12:00) | — |

**Overrun rule** (in order; never skip a gate): (1) move the main-run deadline earlier, (2) sweep only 3e-6, (3) probe on 100 clips, (4) use time up to the hard cap. **The final Stage A must start by T0 + 14:00.**

**Smoke fails twice on log-prob parity (P2):** switch to the text-stream-only fallback (§5) and ship.

---

## 4. Sizing the runs (from the smoke summary)

```
t_update = gen_s + oldlp_s + reflp_s + bwd_s + reward_s      (smoke, at G = 4, 8 clips)
t_dev    = one fast_suite val eval (200 + 40)                  (smoke measures 20 clips → scale ×12)
N_main   ≈ (main_window_s − n_dev · t_dev) / t_update
```

`03_full.sh` computes N_main itself from the deadlines and writes it to `STATUS.md`. Example: t_update = 90 s, 3.25 h window, 7-min dev evals every 50 updates → ≈ 115 updates ≈ 920 clips. If t_update > 150 s: 6 clips per update (keep G) and check that generation runs as one batch of clips × G.

---

## 5. Automatic fallbacks inside `03_full.sh`

| Problem | Action |
|---|---|
| Probe: no feasible weights beat greedy | stop, upload the probe report, print `NO-GO`, exit 0. Submit v9_best. |
| Probe: start times never vary in groups | temp_text +0.2 (max); continue |
| Abort criterion trips (SPEC §10) | roll back to last good checkpoint, halve LR, continue; second trip → stop training, go to selection |
| Audio drift (UTMOS ↓, audio KL ↑) | β_audio 0.02 → 0.05; second time → text-stream-only policy gradient |
| Long pauses / truncation rise (v10's failure) | roll back, double pause-guard and length-guard penalties, continue |
| Deadline reached | stop cleanly; selection uses saved checkpoints |
| HF upload fails | keep on disk, retry in background; never stop training; final upload must finish in `04_final_weights.sh` |
| P2 parity can't be fixed (decided at smoke) | `RL_TEXT_ONLY=1` in `rl.env`: loss and KL on text + pad tokens only; audio follows |

---

## 6. Upload schedule to `namang34/sarvam-s2st-rl` (private)

Background uploads only; scan for `hf_` before each.

| After | Upload |
|---|---|
| `01_prep.sh` | README skeleton, `weights/start/` (once), `inputs/`, `data/`, `tests/P1`, logs, `STATUS.md` |
| `02_smoke.sh` | `tests/P2–P5`, smoke summary, timings, logs |
| probe | `probe/`, `configs/probe_decisions.json` |
| every 25 updates | `runs/<run>/adapters/step_XXXX/` |
| every dev eval | `runs/<run>/logs/`, `eval/val/<run>_step_XXXX/` |
| selection | `eval/val/selection/` |
| `04_final_weights.sh` | `weights/final/` (adapter + merged safetensors + sha256), `TRAINING_RL.md`, `prompt_manifest.jsonl`, `wandb/` offline dir, final `STATUS.md` |
| after the final test eval | `eval/test/` (per-record + consolidated), README before/after table |

---

## 7. What the user does, step by step

1. **Once:** add `RL_ROOT`, `NOISE_DIR`, `V9_BEST_*` paths to `configs/rl.env` when Claude Code asks.
2. **Each ship** (PowerShell, in the folder with the zip):
   ```powershell
   scp rl_job.zip interiit:~/
   ssh interiit "cd ~ && (unzip -o rl_job.zip || python3 -m zipfile -e rl_job.zip .) && ls rl_job"
   ```
3. **First time only** (login node): `cd ~/rl_job && bash scripts/save_rl_secrets.sh && ls -l ~/.rl_secrets` (must show `-rw-------`).
4. **Run** (login node):
   ```bash
   tmux new -s rl-dhana          # or: tmux attach -t rl-dhana
   ~/bin/gpu-attach
   cd ~/rl_job && bash scripts/<job>.sh     # setup_env.sh / 01_prep.sh / 02_smoke.sh / 03_full.sh / 04_final_weights.sh
   ```
   Detach with `Ctrl-b d`.
5. **Report back:** paste the `== SUMMARY ==` block into Claude Code, or `scp interiit:~/rl_job/logs/<file>.log .` and give it the file.
6. **Check later:** `ssh interiit`, `tmux attach -t rl-dhana` or `bash ~/rl_job/scripts/status.sh`; results appear in the HF repo.
