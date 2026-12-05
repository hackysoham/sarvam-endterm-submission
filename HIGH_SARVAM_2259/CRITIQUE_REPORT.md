# SARVAM End-Term Submission Critique Report
## Team 2259 — HIGH_SARVAM_2259

**Audit Date:** 2026-12-05  
**Auditor:** SARVAM End-Term Submission Critique Agent  
**Submission Path:** `E:\sarvam\deliverables\sarvam-endterm-submission\HIGH_SARVAM_2259\`

---

## Executive Summary

| Status | Count |
|--------|-------|
| ✅ PASS | 11 |
| ⚠️ PARTIAL | 3 |
| ❌ FAIL (Critical) | 4 |
| ❌ FAIL (High) | 2 |
| ⚠️ WARNING (Extra Files) | 3 categories |

**Overall Verdict:** **SUBMISSION WILL NOT PASS CRITICAL GATES** — Missing Report PDF and Presentation PDF are **Critical Gate failures**. Missing training-pair manifests jeopardizes **G2 (Fine-Tuning Evidence)**. Extra files violate the strict extra-files rule.

---

## 1. Required Artifacts & File Formats — Itemized Checklist

### 1.1 Mandatory Deliverables (Per §2 Guidelines)

| # | Required Artifact | Expected Path | Status | Evidence / Notes |
|---|-------------------|---------------|--------|------------------|
| 1 | Final Technical Report (PDF, max 8+2+4 pages) | `report/HIGH_SARVAM_2259_report.pdf` | ❌ **FAIL — CRITICAL** | **MISSING** — `report/` folder contains only `.gitkeep` |
| 2 | Presentation Deck (PDF, max 12 slides) | `presentation/HIGH_SARVAM_2259_slides.pdf` | ❌ **FAIL — CRITICAL** | **MISSING** — `presentation/` folder **does not exist** |
| 3 | Live-Demo Fallback Video (MP4, max 3 min, optional) | `presentation/HIGH_SARVAM_2259_demo.mp4` | ❌ **FAIL — HIGH** | **MISSING** — Not present; optional but impacts "Presentation & Live Demo" (5 pts) |
| 4 | Container Info / Registry Digest | `container/container_info.txt` | ✅ **PASS** | Present, complete, shows official container check **PASS** (3/3 sessions) |
| 5 | Complete Code Repository | `code/` | ✅ **PASS** | Comprehensive structure with data_pipeline, training, training_logs, training_pair_construction |
| 5a | TRAINING.md | `code/TRAINING.md` | ✅ **PASS** | Present, documents base checkpoint, SFT, RL stages, reproducibility checklist |
| 5b | model_card.md | `code/model_card.md` | ✅ **PASS** | Present, HF-format model card with architecture, training, metrics, before/after scores |
| 5c | data_card.md | `code/data_card.md` | ✅ **PASS** | Present, documents Part A dataset: 40,732 records, 199.41h, splits, sources |
| 5d | Training Logs | `code/training_logs/` | ✅ **PASS** | Extensive logs for SFT v7/v9/v10 and RL (GRPO); SHA-256 manifest provided |
| 5e | Training-Pair Manifests | `code/training_logs/*/training_pairs.*.jsonl` | ⚠️ **PARTIAL** | **Only summary JSONs exist** — Full per-pair manifests with Part A record ID, target text, Bulbul settings **MISSING** |
| 5f | git_commit.txt | `code/git_commit.txt` | ✅ **PASS** | Present: repo URL + frozen commit `194c560` |
| 6 | Final Part A Manifest (JSONL, §5.2 schema) | `dataset/manifest.jsonl` | ✅ **PASS** | 40,732 records, 148 MB, valid §5.2 schema, 199.41h total |
| 7 | HF Links File | `dataset/hf_links.txt` | ✅ **PASS** | Present with dataset repo, weights repo, base checkpoint, Part A revision |

---

## 2. Gate Conditions Assessment (Critical — Score = 0 if ANY fails)

### G1 — Container Compliance (§5 Streaming Interface)
| Check | Status | Evidence |
|-------|--------|----------|
| Streaming interface (WebSocket `/ws`, port 8000) | ✅ PASS | `container_info.txt`: "Service: 0.0.0.0:8000, WebSocket /ws, GET /health" |
| /health endpoint | ✅ PASS | `container_info.txt`: "Health: HTTP 200 after 8.0 s" |
| Offline self-containment (HF_HUB_OFFLINE=1) | ✅ PASS | `container_info.txt`: "Offline: HF_HUB_OFFLINE=1; no network or home mount required" |
| No C compiler needed at runtime | ✅ PASS | `container_info.txt`: "NO_TORCH_COMPILE=1 (no C compiler needed at runtime)" |
| Official container check | ✅ PASS | `container_info.txt`: "Result: PASS, 3 of 3 sessions passed" |
| Model bundled correctly | ✅ PASS | `container_info.txt`: Model `namang34/sarvam-s2st-rl @ 5dd646dc...`, bundled files listed |

**G1 VERDICT: ✅ PASS**

---

### G2 — Fine-Tuning Evidence
| Required Evidence | Status | Evidence / Gap |
|-------------------|--------|----------------|
| Valid fine-tuned weights | ✅ PASS | HF repo `team2-2-59/sarvam-s2st-rl @ 5dd646dc...` (also in container) |
| Training logs | ✅ PASS | `code/training_logs/` — SFT v7/v9/v10, RL GRPO; `MANIFEST_sha256.tsv` for integrity |
| **Training-pair manifests** (per-pair: Part A record ID, target text, Bulbul settings) | ❌ **FAIL — CRITICAL** | **Only summary files exist** (`training_pairs.summary.json`). The guidelines require full manifests listing **each pair's** Part A record ID, target text used, and Bulbul settings. No `training_pairs.jsonl` or similar per-pair manifest found. |
| Before-vs-after fine-tuning scores | ✅ PASS | `model_card.md` Table (lines 237-246): chrF++ 0.421→0.515, Intent 0.68→0.76, Entity 0.55→0.67, Latency 1.23→1.12s, UTMOS 3.24→3.61. Also `val_results_all.md/csv` for RL variants. |
| Training code SHA-256 | ✅ PASS | `TRAINING.md` and `model_card.md`: `7617f893083df793249593fe96fdb8b18e6d5646c4830a625207806a55ae355a` |
| Provenance of final weights | ✅ PASS | `provenance_final_weights.json` with code SHA, seeds, env, GPU |

**G2 VERDICT: ❌ FAIL — Missing per-pair training manifests**

> **Impact:** Without per-pair manifests, evaluators cannot verify which Part A records were used, what target text (en_text vs en_alt) was chosen, and what Bulbul settings (pace, temperature) were applied per pair. This is a **G2 gate failure**.

---

### G3 — Final Part A Dataset Compliance (§3 + §5.2)
| Requirement | Status | Evidence |
|-------------|--------|----------|
| §5.2 JSONL schema compliance | ✅ PASS | Sample records validated: `id`, `audio`, `duration`, `source`, `sentences[]`, `hi_words[]`, `translation_method`, `speaker_id` all present |
| 200-hour cap | ✅ PASS | `data_card.md`: 199.41 h total (0.59 h under cap) |
| No empty `source` fields | ✅ PASS | `data_card.md` line 37: "No empty `source` fields permitted"; manifest SHA-256 provided |
| Train/Val/Test splits | ✅ PASS | `data_card.md`: Train 37,515 (183.46h), Val 1,219 (5.98h), Test 1,998 (9.97h) — group-aware anti-leakage |
| HF dataset repo + revision | ✅ PASS | `hf_links.txt`: `team2-2-59/sarvam-midterm-dataset @ 485ed9e9...` (also `d2d8f9ed...` for Part A pin) |
| HF weights repo + revision | ✅ PASS | `hf_links.txt`: `team2-2-59/sarvam_hf @ 72098cf...` and `team2-2-59/sarvam-s2st-rl @ 5dd646dc...` |

**G3 VERDICT: ✅ PASS**

---

## 3. Missing Items — Severity Classification

| Item | Severity | Reason |
|------|----------|--------|
| `report/HIGH_SARVAM_2259_report.pdf` | **CRITICAL** | Mandatory deliverable §2; 5 pts for "Final Report"; without it, report score = 0 |
| `presentation/HIGH_SARVAM_2259_slides.pdf` | **CRITICAL** | Mandatory deliverable §2; 5 pts for "Presentation & Live Demo"; without it, presentation score = 0 |
| `presentation/HIGH_SARVAM_2259_demo.mp4` | **HIGH** | Optional but strongly recommended for live-demo fallback; impacts 5-pt presentation score |
| Per-pair training manifests (Part A record ID, target text, Bulbul settings) | **CRITICAL** | Required for **G2 gate**; without it, Fine-Tuning Evidence gate fails → Final KPI = 0 |
| `presentation/` directory | **CRITICAL** | Must exist to hold slides.pdf and demo.mp4 |

---

## 4. File Format & Naming Convention Verification

| File | Expected Naming | Actual | Status |
|------|-----------------|--------|--------|
| Report PDF | `<IITcode>_report.pdf` → `HIGH_SARVAM_2259_report.pdf` | **MISSING** | ❌ |
| Slides PDF | `<IITcode>_slides.pdf` → `HIGH_SARVAM_2259_slides.pdf` | **MISSING** | ❌ |
| Demo MP4 | `<IITcode>_demo.mp4` → `HIGH_SARVAM_2259_demo.mp4` | **MISSING** | ❌ |
| Container Info | `container_info.txt` | `container_info.txt` | ✅ |
| Manifest JSONL | `manifest.jsonl` | `manifest.jsonl` | ✅ |
| HF Links | `hf_links.txt` | `hf_links.txt` | ✅ |
| Git Commit | `git_commit.txt` | `git_commit.txt` | ✅ |
| TRAINING.md | `TRAINING.md` | `TRAINING.md` | ✅ |
| model_card.md | `model_card.md` | `model_card.md` | ✅ |
| data_card.md | `data_card.md` | `data_card.md` | ✅ |

**Note:** The IIT code used in the folder name is `HIGH_SARVAM_2259`. All deliverables must use this exact prefix.

---

## 5. Training-Pair Manifests — Detailed Gap Analysis

**Guideline Requirement (§2, code deliverables):** "Training-pair manifests (listing each pair's Part A record ID, target text used, and Bulbul settings)"

**What Exists:**
- `code/training_logs/01_v7_sft/hf_step_00002550/training_pairs.summary.json` — Aggregate summary only (counts, hours, Bulbul config at dataset level)
- `code/training_logs/02_v9_sft/hf_step_00001500/training_pairs.summary.json` — Silencing/trim summary only

**What Is Missing:**
- **Per-pair JSONL manifest** with one line per training pair containing:
  - `part_a_record_id` — The exact `id` from the Part A `manifest.jsonl`
  - `target_text` — Which English text was used (`en_text` or one of `en_alt` alternatives)
  - `bulbul_settings` — Per-pair `pace` and `temperature` (the `pair_selection.py` code shows these can vary per pair via `synthesis.pace` and `synthesis.temperature`)

**Evidence from Code:** The `pair_selection.py` (lines 493-536, 539-567) generates `_pair_record` with `part_a.record_id`, `part_b.en_text`, and `synthesis` (model, voice, language_code, speech_sample_rate, pace, temperature). This output should be written as a JSONL manifest but **is not present in the submission**.

**Remediation:** Run `prepare_pair_manifest()` with `sample_size=None` (all eligible records) to generate the full per-pair manifest JSONL. Place it in `code/training_logs/` or a dedicated `code/training_pair_manifests/` directory.

---

## 6. HF Links File Validation

**File:** `dataset/hf_links.txt`

| Required Entry | Present | Value |
|----------------|---------|-------|
| Private HF Dataset Repo URL | ✅ | `team2-2-59/sarvam-midterm-dataset` |
| Dataset Revision (commit hash) | ✅ | `485ed9e95b5ed505bbe2025e92a0b49e6c2a390d` |
| Private HF Fine-tuned Weights Repo URL | ✅ | `team2-2-59/sarvam_hf` |
| Weights Revision (commit hash) | ✅ | `72098cff11cf934606eaf362770f1575c424c17c` |
| Base Checkpoint Repo (optional but good) | ✅ | `dhruvsarvam/sarvam-base-checkpoint @ d11f5f7a...` |
| Part A Record ID Pin Revision | ✅ | `d2d8f9ed6157fc824a93c227bed1e1160d3a2896` |

**Status:** ✅ **COMPLETE** — All required entries present with exact revisions.

---

## 7. Container Info Validation

**File:** `container/container_info.txt`

| Required Field | Present | Value |
|----------------|---------|-------|
| Format / Location | ✅ | Enroot squashfs `.sqsh` at `/home/ext_team2259_.../submission/2259.sqsh` |
| Size & SHA-256 | ✅ | 11.1 GB, `5b8fd2f180f0533ab7b25041c00b4ea3b67dc9db7ea7b88ea9135992d661b954` |
| Base Image | ✅ | `nvidia/cuda:12.8.1-base-ubuntu24.04` |
| Python / Entrypoint / Command | ✅ | Python 3.12 venv, `/etc/rc`, `cd /app && /opt/venv/bin/python -m server` |
| Service (port, WS path, health) | ✅ | `0.0.0.0:8000, WebSocket /ws, GET /health` |
| Model Reference | ✅ | `namang34/sarvam-s2st-rl @ 5dd646dc...` + bundled files |
| Offline Self-Containment | ✅ | `HF_HUB_OFFLINE=1`, `NO_TORCH_COMPILE=1` |
| Official Container Check Result | ✅ | **PASS, 3 of 3 sessions passed** |

**Status:** ✅ **COMPLETE AND COMPLIANT**

---

## 8. Extra Files — Strict Extra-Files Rule Violation

The guidelines state a **strict extra-files rule**. The following should be removed before submission:

| Category | Files | Count | Severity |
|----------|-------|-------|----------|
| **Python bytecode (`__pycache__/` + `.pyc`)** | Throughout `code/training_pair_construction/`, `code/training/sarvam_lora_v2/`, `code/training/rl/`, `code/training/lora_scaling_bundle/` | 30+ files | **HIGH** — Must not be in submission |
| **`.gitkeep` placeholder files** | `container/.gitkeep`, `dataset/.gitkeep` | 2 files | **MEDIUM** — Not required deliverables |
| **W&B Offline Run Artifacts** | `code/training_logs/02_v9_sft/full_run_local_wandb/` — includes `.wandb`, `.wandb.syncstate`, `.wandb.synced`, `wandb-metadata.json`, `wandb-summary.json`, `requirements.txt`, `output.log`, debug logs, PNG images | 15+ files | **HIGH** — Internal tooling artifacts, not deliverables |
| **Duplicate/Redundant Logs** | `code/training_logs/04_rl_gspo/repo_logs/` duplicates `smoke/` and `prep/` content already in `training_logs/` | 20+ files | **MEDIUM** — Redundant |

**Action Required:** Clean submission directory to contain **only** the required deliverables listed in §2.

---

## 9. Remediation Steps — Priority Order

### 🔴 PRIORITY 0 — BLOCKERS (Must fix before submission, else score = 0)

| # | Action | Command / Steps |
|---|--------|-----------------|
| 1 | **Create `report/HIGH_SARVAM_2259_report.pdf`** | Write final technical report (max 8 pages + 2 refs + 4 appendix). Place at `report/HIGH_SARVAM_2259_report.pdf`. |
| 2 | **Create `presentation/` directory** | `mkdir presentation` |
| 3 | **Create `presentation/HIGH_SARVAM_2259_slides.pdf`** | Build ≤12-slide deck. Export as PDF. |
| 4 | **Generate per-pair training manifests** | Run `prepare_pair_manifest()` from `pair_selection.py` with `sample_size=None` for each training stage (v7, v9, v10, RL). Output JSONL files to `code/training_pair_manifests/` with naming like `training_pairs_v9.jsonl`, `training_pairs_rl.jsonl`. Each line must include: `part_a_record_id`, `target_text` (which `en_text`/`en_alt` used), `bulbul_settings` (`pace`, `temperature`). |
| 5 | **Record demo video (optional but recommended)** | Record ≤3 min live-demo fallback. Save as `presentation/HIGH_SARVAM_2259_demo.mp4`. |

### 🟠 PRIORITY 1 — CLEANUP (Required for extra-files rule compliance)

| # | Action | Command |
|---|--------|---------|
| 6 | Remove all `__pycache__` directories | `find code -name "__pycache__" -type d -exec rm -rf {} +` |
| 7 | Remove all `.pyc` files | `find code -name "*.pyc" -delete` |
| 8 | Remove `.gitkeep` files | `rm container/.gitkeep dataset/.gitkeep` |
| 9 | Remove W&B offline artifacts | `rm -rf code/training_logs/02_v9_sft/full_run_local_wandb/` |
| 10 | Deduplicate RL logs | Keep only `code/training_logs/04_rl_gspo/training_logs/`; remove `repo_logs/smoke/` and `repo_logs/prep/` if redundant |

### 🟡 PRIORITY 2 — VERIFICATION

| # | Action |
|---|--------|
| 11 | Verify `manifest.jsonl` SHA-256 matches `data_card.md` and `git_commit.txt` |
| 12 | Verify `hf_links.txt` revisions match actual HF repos (private, shared with Sarvam) |
| 13 | Verify `container_info.txt` SHA-256 matches the actual `.sqsh` on cluster |
| 14 | Verify `git_commit.txt` hash `194c560` matches the frozen commit of the submission repo |
| 15 | Run official container check again on clean submission |

---

## 10. Final Score Projection (If All Fixed)

| Criterion | Max Pts | Projected (if fixed) |
|-----------|---------|----------------------|
| Translation Quality | 12 | 10-12 (model_card shows chrF++ 0.515) |
| Intent Accuracy | 18 | 14-16 (model_card shows 0.76) |
| Entity Accuracy | 18 | 13-15 (model_card shows 0.67) |
| Latency | 16 | 12-14 (model_card shows 1.12s first word) |
| Audio Quality & Naturalness | 6 | 5-6 (UTMOS 3.61) |
| Final Report | 5 | **5** (if report.pdf submitted) |
| Presentation & Live Demo | 5 | **4-5** (if slides + demo submitted) |
| **TOTAL** | **80** | **63-73** |

**Current Projected Score (as-is): 0** — G2 gate fails + missing report/presentation.

---

## Appendix: File Tree (Clean Target State)

```
HIGH_SARVAM_2259/
├── report/
│   └── HIGH_SARVAM_2259_report.pdf          ← CREATE
├── presentation/
│   ├── HIGH_SARVAM_2259_slides.pdf          ← CREATE
│   └── HIGH_SARVAM_2259_demo.mp4            ← CREATE (optional)
├── container/
│   └── container_info.txt                    ✅ KEEP
├── dataset/
│   ├── manifest.jsonl                        ✅ KEEP
│   └── hf_links.txt                          ✅ KEEP
└── code/
    ├── TRAINING.md                           ✅ KEEP
    ├── model_card.md                         ✅ KEEP
    ├── data_card.md                          ✅ KEEP
    ├── git_commit.txt                        ✅ KEEP
    ├── data_pipeline/                        ✅ KEEP (source only)
    ├── training/                             ✅ KEEP (source only)
    ├── training_pair_construction/           ✅ KEEP (source only)
    ├── training_logs/                        ✅ KEEP (logs + MANIFEST_sha256.tsv)
    │   ├── 01_v7_sft/
    │   ├── 02_v9_sft/
    │   ├── 03_v10_sft/
    │   ├── 04_rl_gspo/
    │   └── MANIFEST_sha256.tsv
    └── training_pair_manifests/              ← CREATE (per-pair JSONLs)
        ├── training_pairs_v7.jsonl
        ├── training_pairs_v9.jsonl
        ├── training_pairs_v10.jsonl
        └── training_pairs_rl.jsonl
```

---

**End of Critique Report**  
*Generated by SARVAM End-Term Submission Critique Agent — 2026-12-05*