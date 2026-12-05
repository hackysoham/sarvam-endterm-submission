# End-to-End Dataset Splitting Pipeline Guide

This guide details the complete architecture, algorithms, schemas, and execution steps for partitioning the Sarvam Hindi→English speech-to-speech dataset and publishing the resulting split repository to Hugging Face under the finalized **92 / 3 / 5** distribution.

---

## 1. High-Level Architecture

The splitting pipeline acts as a **zero-copy coordinator**. It connects the three existing data assets, performs leak-free grouping and stratification, tags challenge subsets, and outputs lightweight JSONL pointer manifests to a new Hugging Face repository.

```
┌─────────────────────────────────┐                 ┌──────────────────────────────────────────────────┐
│ Hindi Source (Part A)           │                 │ English Targets, Alignments & Transcripts        │
│ team2-2-59/sarvam-midterm-ds    │                 │ samplergugu/sarvam-checkpoint-ft-pairs           │
│ • manifest.jsonl                │                 │ • english_head_trimmed/ (40,732 WAVs, 24kHz)     │
│ • audio/ (40,732 Hindi WAVs)    │                 │ • mfa_alignments/part_*.jsonl (40,732 aligned)   │
│                                 │                 │ • trim_plan.jsonl & mfa_alignments/manifest.json │
└────────────────┬────────────────┘                 └─────────────────────────┬────────────────────────┘
                 │                                                            │
                 └──────────────────────────────┬─────────────────────────────┘
                                                ▼
                             ┌──────────────────────────────────────┐
                             │       In-Memory Metadata Join        │
                             │       Key: record "id"               │
                             │       RAM usage: ~150 MB             │
                             └──────────────────┬───────────────────┘
                                                │
                                                ▼
                             ┌──────────────────────────────────────┐
                             │     Anti-Leakage Grouping            │
                             │     Derive atomic "group_id"         │
                             │     Zero speaker / recording leak    │
                             └──────────────────┬───────────────────┘
                                                │
                                                ▼
                             ┌──────────────────────────────────────┐
                             │    Stratified 92 / 3 / 5 Split       │
                             │    • Real: 92% Tr / 3% Val / 5% Te   │
                             │    • Synth: 92% Tr / 3% Val / 5% Te  │
                             └──────────────────┬───────────────────┘
                                                │
                                                ▼
                             ┌──────────────────────────────────────┐
                             │     Challenge Subsets Tagging        │
                             │     • Numbers & Entities             │
                             │     • Intent & Self-Repairs          │
                             │     • Hinglish (CMI ≥ 15)            │
                             │     • Long-Lag Clauses (≥30s)        │
                             └──────────────────┬───────────────────┘
                                                │
                                                ▼
                             ┌──────────────────────────────────────┐
                             │    Integrity Gate Assertions         │
                             │    • Total clips == 40,732           │
                             │    • Train ∩ Val ∩ Test == ∅         │
                             │    • Real Test synthetic count == 0  │
                             └──────────────────┬───────────────────┘
                                                │
                                                ▼
                             ┌──────────────────────────────────────┐
                             │    New Hugging Face Repository       │
                             │    (Metadata + JSON Pointers Only)   │
                             │    Zero Audio Duplication            │
                             └──────────────────────────────────────┘
```

---

## 2. Input Data Sources & Join Logic

The two upstream repositories are joined on the unique clip identifier (`id`):

| Asset | Hugging Face Repository | Source Files | Joined Fields |
| :--- | :--- | :--- | :--- |
| **Hindi Data (Part A)** | `team2-2-59/sarvam-midterm-dataset` | `manifest.jsonl` | `hi_text`, `hi_words`, `duration`, `source`, `speaker_id` |
| **English Audio (Trimmed)** | `samplergugu/sarvam-checkpoint-ft-pairs` | `trim_plan.jsonl` | `dst_path`, `head_before`, `target`, `trim`, `flag` |
| **English Alignments & Text** | `samplergugu/sarvam-checkpoint-ft-pairs` | `mfa_alignments/part_*.jsonl` | `en_text`, `normalized_text`, `words` (word timestamps), `phones` (ARPAbet) |

Because all 40,732 records share the exact same `id` (e.g., `public_scraped_fleurs_hindi_00007b77036913af` or `rec-vc-000001`), the join is an $O(N)$ hash-map operation taking $< 3$ seconds. All 40,732 clips in `mfa_alignments/` are confirmed 100% aligned (`counts.aligned == 40732`).

---

## 3. Anti-Leakage Grouping Rules

To ensure strict independence between training and evaluation, every clip is assigned an indivisible `group_id`:

```
                       Atomic Group Assignment Logic
┌───────────────────────────────┬──────────────────────────────┬────────────────────────────────────────────────────────┐
│ Audio Category                │ Metadata Check               │ Assigned group_id                                      │
├───────────────────────────────┼──────────────────────────────┼────────────────────────────────────────────────────────┤
│ 1. Volunteer Speech           │ id.startswith("volunteer_")  │ f"volunteer_spk_{speaker_id}"                          │
│                               │                              │ (Keeps all 14 prompts by speaker X in one split)       │
├───────────────────────────────┼──────────────────────────────┼────────────────────────────────────────────────────────┤
│ 2. Public with Speaker ID     │ bool(speaker_id) is True     │ f"{corpus}:{speaker_id}"                               │
│    (FLEURS, Kathbath, Lahaja) │                              │ (Prevents speaker timbre leakage)                      │
├───────────────────────────────┼──────────────────────────────┼────────────────────────────────────────────────────────┤
│ 3. Public Broadcast Audio     │ speaker_id is None / empty   │ f"{corpus}:{source.source_file}"                       │
│    (Shrutilipi, IndicVoices)  │                              │ (All overlapping cuts of same audio stay together)     │
├───────────────────────────────┼──────────────────────────────┼────────────────────────────────────────────────────────┤
│ 4. Voice-Cloned / Synthetic   │ source.synthetic is True     │ f"omnivoy_voice_{source.voice}"                        │
│    (OmniVoice 220 voices)     │                              │ (Synthetic voice profile remains unseen in test)       │
└───────────────────────────────┴──────────────────────────────┴────────────────────────────────────────────────────────┘
```

**The Hard Invariant:**
$$\text{Groups}(\text{Train}) \cap \text{Groups}(\text{Val}) \cap \text{Groups}(\text{Test}) = \emptyset$$

---

## 4. Stratified 92 / 3 / 5 Partitioning Algorithm

The dataset is partitioned using a **Constrained Greedy Bin-Packing Algorithm** running independently on the **Real Speech** pool and the **Synthetic Speech** pool:

### Target Quotas:

| Stream | Pool Size | Train Quota (92%) | Val Quota (3%) | Test Quota (5%) |
| :--- | :--- | :--- | :--- | :--- |
| **Real Speech** | 112.91 h (29,502 clips) | **103.88 h** (~27,141 clips) | **3.39 h** (~885 clips) | **5.65 h** (~1,475 clips) |
| **Synthetic Speech** | 86.50 h (11,230 clips) | **79.58 h** (~10,332 clips) | **2.60 h** (~337 clips) | **4.33 h** (~562 clips) |
| **Total** | **199.41 h (40,732 clips)** | **183.46 h (~37,473 clips)** | **5.98 h (~1,222 clips)** | **9.97 h (~2,037 clips)** |

### Algorithm Steps:
1. **Cluster by Group**: Aggregate total duration and clip count per `group_id`.
2. **Stratum Sorting**: Within each corpus/source stratum, sort groups by total duration descending.
3. **Greedy Allocation**: Assign each group to the split bucket whose current accumulated hours are farthest below its target ratio ($92\% : 3\% : 5\%$).
4. **Volunteer Guard**: Explicitly reserve ~3–4 volunteer speakers for Val and ~5 volunteer speakers for Test to guarantee representation of controlled microphone conditions.

---

## 5. Automated Challenge Tagging Logic

During the pass, every record is tagged with 4 boolean challenge flags using compiled regex and metadata conditions.

```python
# 1. Numbers & Financial Entities (Entity Accuracy KPI - 18 pts)
RE_NUMBERS_HI = re.compile(r"(लाख|करोड़|हज़ार|सौ|रुपय|खाता|ओटीपी|पीएनआर|आईएफएससी|[०-९0-9])")
RE_NUMBERS_EN = re.compile(r"\b(lakh|crore|thousand|hundred|rupees?|account|otp|pnr|ifsc|\d+)\b", re.I)
is_challenge_numbers = bool(RE_NUMBERS_HI.search(hi_text) or RE_NUMBERS_EN.search(en_text))

# 2. Intent & Self-Repairs (Intent Accuracy KPI - 18 pts)
RE_REPAIR = re.compile(r"(मेरा मतलब|नहीं नहीं|माफ कीजिए|यानी|सॉरी|\b\w+-\s+\w+)")
RE_NEGATION = re.compile(r"(\bनहीं\b|\bमत\b|\bना\b|\bnot\b|\bnever\b|\bno\b|\bneither\b)", re.I)
is_challenge_repair = bool(RE_REPAIR.search(hi_text) or RE_NEGATION.search(hi_text) or record.get("has_repair", False))

# 3. Hinglish & High Code-Mixing
is_challenge_hinglish = bool(record.get("cmi", 0) >= 15.0 or "mucs" in corpus.lower())

# 4. Long Latency Stress Test (Latency KPI - 16 pts)
is_challenge_long_lag = bool(duration >= 30.0 and len(record.get("sentences", [])) >= 2)
```

---

## 6. Target Hugging Face Repository Structure

The new repository will be created via `huggingface_hub.HfApi(token=...)` with the following clean layout:

```
<target-user-or-org>/<new-repo-name>/
├── README.md                           # Dataset card with split distributions & provenance
├── config.json                         # Pinned source commit hashes, seed, parameters
│
├── splits/                             # Primary partition manifests
│   ├── train.jsonl                     # 37,473 training records (183.46 h)
│   ├── val.jsonl                       # 1,222 validation records (5.98 h)
│   ├── val_real.jsonl                  # Filtered view: 885 real validation records
│   ├── val_synthetic.jsonl             # Filtered view: 337 synthetic validation records
│   ├── test.jsonl                      # 2,037 combined test records (9.97 h)
│   ├── test_real.jsonl                 # PRIMARY TEST: 1,475 unseen real human records
│   └── test_synthetic.jsonl            # SECONDARY TEST: 562 unseen synthetic records
│
└── challenges/                         # Ready-to-evaluate challenge slices
    ├── numbers_and_entities.jsonl      # Test clips with amounts, numbers, accounts
    ├── intent_and_repairs.jsonl        # Test clips with self-repairs, negations
    ├── hinglish_codemix.jsonl          # Test clips with CMI ≥ 15
    └── long_latency.jsonl              # Test clips with duration ≥ 30 s
```

---



## 8. Automated Gate Verification (Pre-Push Checks)

Before pushing the splits to Hugging Face, the pipeline executes rigorous gate checks:
1. `assert total_clips == 40732`
2. `assert len(train_groups & val_groups) == 0`
3. `assert len(train_groups & test_groups) == 0`
4. `assert len(val_groups & test_groups) == 0`
5. `assert all(r["metadata"]["synthetic"] is False for r in test_real_records)`
6. `assert abs(train_hours / total_hours - 0.92) < 0.005`
7. `assert abs(val_hours / total_hours - 0.03) < 0.003`
8. `assert abs(test_hours / total_hours - 0.05) < 0.003`

---

## 9. Next Step to Execute

All logic, schemas, and verification assertions are defined. To build the repository:
1. **Provide the target Hugging Face repository name**
