# RL addendum: private repo checks + final test evaluation (2026-12-04)

This file **amends** `RL_SPEC.md` (v2) and `RL_RUNBOOK.md` (v2). Where they disagree, this file wins. In particular it **replaces** the runbook's plan to run the final test eval with the `eval_job` split plan (RUNBOOK §2 last paragraph, §3 rows 10:45–12:00) and SPEC §11 "Final".

---

## 1. What is already integrated, and what this adds

| Evaluation | Where | Status |
|---|---|---|
| Dev evals during training (val suite 200 + 40 noise-only, text-stream timing, chrF / flips / entities / start / end / L3-style / long pauses / UTMOS / noise-only) | `03_full.sh` (`dev_eval.py`, from `fast_suite`) | in the plan |
| Selection (LoRA scale × text temperature, 5 val evals) | `03_full.sh` (`select.py`) | in the plan |
| **Final test eval of the RL pick, comparable to v9_best's official numbers** | **was not integrated** | **added here: `05_final_eval.sh` + `compare_final.py`** |

---

## 2. Private repo: hard guarantees

Add to `hub.py` and call at the start of **every** script that touches the repo (`01_prep.sh` … `05_final_eval.sh`):

1. `create_repo("namang34/sarvam-s2st-rl", repo_type="model", private=True, exist_ok=True, token=HF_TOKEN_RESULTS)`.
2. Then `repo_info(...)`: **assert `.private is True`.** If the repo already exists and is **public**, print `FAIL: results repo is public`, upload nothing, exit non-zero. Never change its visibility in code.
3. The code must contain **no** call that can make it public (`update_repo_visibility`, `update_repo_settings(private=False)`, `private=False` anywhere). Add a local test (L6) that greps the code for these and fails if found.
4. Each script's summary prints `repo: namang34/sarvam-s2st-rl private=True`.

Reason: the repo holds merged weights, and the problem statement forbids redistributing the checkpoint.

---

## 3. Final test eval: same pipeline as v9_best's official numbers

v9_best's test results (`per_record_results_65_dep40.jsonl`, run tag `v9xdep040ta060`, `stage_a_mode: calibrated rebuild`) came from the **official eval pipeline**, local copy `D:\InterIIT\v9_bundle\x065_eval_pipeline\`. The RL pick must go through **exactly the same pipeline and settings**, or the before/after comparison is not paired or fair.

### What that pipeline does (read these files first)
- `cluster/eval_scaled_run.sh`: secret check, then 6 staggered streaming shards (`SARVAM_EVAL_SHARD=k/n`, Stage A only) on all 1,998 test clips; merge the shards; **calibrated rebuild** (`cluster/rebuild_calibrated.py SRC DST 0.0248`); then `run_evaluation(...)` scoring; copy results to `~/eval_runs/`.
- `cluster/eval_live.py`: overlapped variant that scores clips while the shards are still generating (faster). `cluster/eval_shards_only.sh`: Stage A only.
- `evaluation/run_eval.py`: the 14 metrics (Whisper ASR, MetricX, LLM judge T3/I1, NLI, entities, L3 via IndicTrans2, UTMOS, DNSMOS, long pauses).
- `src/sarvam_lora_sft/evaluation.py`: `prepare_model_folder`, `eval_command`, `run_evaluation`, `collect_secrets`, `preflight_tokens`, `test_id_info`.
- On the cluster it ran from `~/sarvam_v7/lora_finetuning` with `configs/variants/v9_eval.yaml`, test ids `~/sarvam_v7_data/splits/test.jsonl` (**sha256 prefix `2910825e`, 1,998 ids**, asserted), outputs under `/mnt/localssd/$USER/eval_runs/`.

### Fixed settings (must match v9_best's run)
- Same test-id file (sha `2910825e`); same shard count (6); same calibrated rebuild shift (**0.0248 s**); same scoring code and judge model; same seed.
- **Find the exact launcher and settings used for `v9xdep040ta060`** (depth scale 0.4, audio temperature 0.6, text temperature) on the cluster (`~/sarvam_v7/lora_finetuning/cluster/`, logs `/mnt/localssd/$USER/eval_x*.log`, `~/eval_runs/`). If they can't be found from the local files, ask the user once for that launcher's path. The RL pick runs with **the same settings except** the weights and the sampling settings `select.py` chose (scale, text temperature). Record any difference in `TRAINING_RL.md`.

### How the RL weights enter the pipeline
- `prepare_model_folder(config, ckpt)` was given an **adapter checkpoint folder** (with `SCALED_FROM.json`). Check how the dep040 variant was passed. Then make `04_final_weights.sh` export the RL pick in a form the same function accepts:
  - preferred: a full merged `model.safetensors` (v9_best recipe + RL LoRA at the chosen scale) in the base checkpoint's key format, loadable by the same loader as the official eval; or
  - an adapter folder plus a recipe file, if that's what `prepare_model_folder` expects.
- Before the full run: a **5-clip Stage A smoke** through the official pipeline that loads the RL weights, and **also v9_best on the same 5 clips greedy**. The v9_best outputs must match its earlier official per-record text on those clips (proves the pipeline and settings are the same). Print `PASS:` / `FAIL:`.

### Secrets for the final eval
Reuse the official pipeline's existing mechanism (`collect_secrets`; it needs `HF_TOKEN` for the dataset, `HF_TOKEN_IT` for IndicTrans2, `LLM_API_KEYS` for the judge), which the **user** supplies the same way as for v9_best's run. Do not put them in code, logs or the repo. Uploading the results uses `HF_TOKEN_RESULTS` from `~/.rl_secrets`.

---

## 4. New scripts

| Script | What |
|---|---|
| `scripts/05_final_eval.sh` | private-repo check → 5-clip smoke (above) → 6-shard Stage A on the full test set for the RL pick → merge → calibrated rebuild (0.0248) → scoring (use the `eval_live.py` overlapped mode if it works with our weights) → copy results to `~/rl_job/eval/test/` → `compare_final.py` → upload `eval/test/` and the README table. Resumable; `--deadline`; ends with `== SUMMARY ==`. |
| `rl/compare_final.py` | Paired comparison on all 1,998 test ids: **RL vs v9_best** (`per_record_results_65_dep40.jsonl`, packed into `inputs/`) and RL vs base (`per_record_results_base.jsonl`; flag that base was run in "batched" mode, so its latency is not strictly comparable). Per metric: means, paired difference, 95% paired bootstrap CI; overall, real slice, synthetic slice; latency medians and p90 (start, L3, end, LAAL); counts of clips with long pauses and length ratio < 0.8 (the v10 failure); win rates per clip. Writes `final_comparison.json` and `final_comparison.md`. |

`04_final_weights.sh` must also write the exported weights' sha256 and the exact settings `05_final_eval.sh` will use.

---

## 5. Timeline change

The official pipeline takes much longer than the split plan. Estimate it from the earlier official runs' logs (`eval_x*.log` timestamps) and write the number into `STATUS.md`. Until measured, assume **≈ 3–3.5 h** (Stage A shards + rebuild + scoring, overlapped).

| Change | New value |
|---|---|
| Main-run deadline (`03_full.sh`) | **T0 + 9:00** (was 10:00) |
| Selection + `04_final_weights.sh` | T0 + 9:00 – 9:45 |
| `05_final_eval.sh` | starts by **T0 + 9:45**, must end by **T0 + 13:30** |
| Buffer | to T0 + 15:00 (hard cap) |
| Latest start of `05_final_eval.sh` | **T0 + 11:00**; if later, run Stage A + rebuild + text/latency metrics first and report, then finish the slow scorers (LLM judge, MetricX) after the cap is no longer binding; label those as late. |

If the measured eval time is shorter, give the time back to the main run.

---

## 6. Decision rule (unchanged, restated)

- **RL vs v9_best is decided on val** by `select.py` (SPEC §11) **before** the test run. The test run reports the result. It does not choose among RL checkpoints, scales or temperatures.
- If the test result contradicts val badly (RL worse than v9_best beyond the CI on chrF++, flips, entity recall or UTMOS), say so plainly in the summary and in `final_comparison.md`. **The user decides** what to submit.

---

## 7. Local tests to add

- L6: no visibility-changing call anywhere in the code; `hub.py` asserts `private is True`.
- L7: `compare_final.py` on the two existing files (`per_record_results_65_dep40.jsonl` vs `per_record_results_v10.jsonl` as a stand-in, 1,000 shared ids). Expected: MetricX +0.70, L3 +1.61 s for v10 vs v9_best (matches the earlier analysis in `claude/eval-v10-vs-v9best.md`).
- L8: `bash -n` + shellcheck on `04_final_weights.sh` and `05_final_eval.sh`.
