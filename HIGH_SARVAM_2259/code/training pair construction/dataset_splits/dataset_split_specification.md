# Dataset Split Specification: Sarvam Hindi→English S2ST

## 1. Executive Summary & Core Invariants

This document formalizes the production-ready partitioning architecture for the **40,732 speech-to-speech training pairs (199.41 hours)**. The design is specifically optimized for **single-epoch LoRA supervised fine-tuning (SFT)** of the **Hibiki-Zero 3B** streaming speech-to-speech model.

### Key Invariants:
1. **Asymmetric 92 / 3 / 5 Distribution**: Maximizes the training partition to **183.46 hours (~37,473 clips)** for 1-epoch exposure, retains a lean **5.98-hour (~1,222 clips)** validation set for sub-epoch checkpoint selection and decoding parameter sweeps, and preserves a rigorous **9.97-hour (~2,037 clips)** held-out test set.
2. **Zero Acoustic & Semantic Leakage**: Strict group-level splitting by human speaker identity, original source recording, and synthetic voice profile.
3. **Dual Benchmark Evaluation**: Complete separation into a **Primary Real Test Set** (mimicking hidden competition evaluation) and a **Secondary Synthetic Test Set** (measuring voice-cloning generalization).
4. **KPI Challenge Subsets**: Granular slicing for numbers/amounts, conversational repairs, negations, and high code-mixing (Hinglish).
5. **Zero-Audio Duplication**: The downstream repository hosts lightweight JSONL manifests containing direct pointers to the source Hindi audio and English head-trimmed targets.

---

## 2. Partition Budget (92 / 3 / 5)

The total dataset contains **199.41 hours** across 40,732 clips, broken down into **112.91 hours of real speech (56.6%)** and **86.50 hours of synthetic voice-cloned speech (43.4%)**.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                              TOTAL DATASET: 199.41 HOURS                               │
├───────────────────────────────────┬──────────────────────────────────┬─────────────────┤
│ Partition                         │ Hours (Quota)                    │ Clip Count      │
├───────────────────────────────────┼──────────────────────────────────┼─────────────────┤
│ Train (92.0%)                     │ 183.46 h                         │ ~37,473 clips   │
│ Validation (3.0%)                 │ 5.98 h                           │ ~1,222 clips    │
│ Test (5.0%)                       │ 9.97 h                           │ ~2,037 clips    │
└───────────────────────────────────┴──────────────────────────────────┴─────────────────┘
```

### Detailed Breakdown by Audio Stream:

| Split Stream | Total Hours | Clips | Real Component (56.6%) | Synthetic Component (43.4%) | Purpose / Evaluation Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Train (92%)** | **183.46 h** | **~37,473** | **~103.88 h** (~27,141 clips) | **~79.58 h** (~10,332 clips) | Maximized training exposure for 1-epoch LoRA |
| **Validation (3%)** | **5.98 h** | **~1,222** | **~3.39 h** (~885 clips) | **~2.60 h** (~337 clips) | Fast step-level checkpoint selection & decode tuning |
| **Test (Dual 5%)** | **9.97 h** | **~2,037** | **~5.65 h** (~1,475 clips) | **~4.33 h** (~562 clips) | Uncompromised benchmark & G2 submission evidence |

---

## 3. Anti-Leakage Grouping Rules

Every clip is assigned an indivisible `group_id`. **All clips sharing the same `group_id` must be assigned to the exact same split.**

$$\text{Speakers}(\text{Train}) \cap \text{Speakers}(\text{Val}) \cap \text{Speakers}(\text{Test}) = \emptyset$$

```
                                    Grouping Table
┌─────────────────────────┬──────────────────────────────┬───────────────────────────────────────┐
│ Source Domain           │ Atomic Group Key (`group_id`)│ Anti-Leakage Invariant                │
├─────────────────────────┼──────────────────────────────┼───────────────────────────────────────┤
│ Volunteer Audio         │ `volunteer_spk_{speaker_id}` │ All 14 prompt takes of the same       │
│ (99 speakers)           │                              │ volunteer stay strictly in one split. │
├─────────────────────────┼──────────────────────────────┼───────────────────────────────────────┤
│ Public Audio with Spk   │ `{corpus}:{speaker_id}`      │ Speaker timbre, accent, and cadence   │
│ (FLEURS, Kathbath)      │                              │ never cross splits.                   │
├─────────────────────────┼──────────────────────────────┼───────────────────────────────────────┤
│ Long Broadcast Audio    │ `{corpus}:{source_file}`     │ Overlapping crops and room microphone │
│ (Shrutilipi, IV-R)      │                              │ acoustics stay within one split.      │
├─────────────────────────┼──────────────────────────────┼───────────────────────────────────────┤
│ Voice-Cloned / Synth    │ `voice_{source.voice}`       │ Cloned voice profile & timbre remain  │
│ (220 OmniVoice voices)  │                              │ unseen in the synthetic test set.     │
└─────────────────────────┴──────────────────────────────┴───────────────────────────────────────┘
```

---

## 4. Dual Evaluation & KPI Challenge Slices

### A. Dual Test Sets
1. **Primary Real Test Set (`test_real.jsonl`, ~5.65 h / ~1,475 clips)**:
   - Exclusively real human recordings.
   - Primary metric reported for the competition benchmark (matches the hidden real evaluation).
2. **Secondary Synthetic Test Set (`test_synthetic.jsonl`, ~4.33 h / ~562 clips)**:
   - Exclusively voice-cloned recordings.
   - Evaluates vocabulary robustness and entity retention on synthetic speech without biasing real caller scoring.

### B. Challenge Tags (Granular Evaluation Subsets)
Every record in `val` and `test` contains a `challenge_tags` dictionary:
- `is_challenge_numbers`: Contains quantities, amounts (*lakh*, *crore*), currency, dates, OTPs, or account digits (**Entity Accuracy KPI: 18 pts**).
- `is_challenge_repair`: Contains explicit conversational repairs, self-corrections, or negations (**Intent Accuracy KPI: 18 pts**).
- `is_challenge_hinglish`: Code-Mixing Index $\text{CMI} \ge 15$ (**Hinglish fluency & code-switching**).
- `is_challenge_long_lag`: Duration $> 30\text{ s}$ with complex Hindi SOV clause ordering (**Streaming Latency KPI: 16 pts**).

---

## 5. Manifest Schema (Metadata & Pointers Only)

Each record in `splits/*.jsonl` links the upstream repositories without duplicating audio:

```json
{
  "id": "public_scraped_fleurs_hindi_00007b77036913af",
  "split": "test",
  "eval_stream": "real",
  "group_id": "fleurs_hindi:spk_0142",
  "duration": 13.59,
  
  "hindi": {
    "repo": "team2-2-59/sarvam-midterm-dataset",
    "audio_path": "audio/public_scraped_fleurs_hindi_00007b77036913af.wav",
    "text": "मैंने कल शाम को बाजार जाकर कुछ फल और सब्जियां खरीदीं।",
    "words": [
      {"w": "मैंने", "start": 0.42, "end": 0.71},
      {"w": "कल", "start": 0.72, "end": 0.95}
    ]
  },
  
  "english": {
    "repo": "samplergugu/sarvam-checkpoint-ft-pairs",
    "audio_path": "english_head_trimmed/part_0/public_scraped_fleurs_hindi_00007b77036913af.wav",
    "text": "Even standing amidst the thousand-year-old ruins, it is easy to bring to mind...",
    "duration": 17.923,
    "words": [
      {"word": "even", "start": 3.83, "end": 4.07},
      {"word": "standing", "start": 4.07, "end": 4.45}
    ],
    "phones": [
      {"phone": "IY0", "start": 3.83, "end": 3.91},
      {"phone": "V", "start": 3.91, "end": 3.98},
      {"phone": "AH0", "start": 3.98, "end": 4.04},
      {"phone": "N", "start": 4.04, "end": 4.07}
    ]
  },
  
  "challenge_tags": {
    "is_challenge_numbers": false,
    "is_challenge_repair": false,
    "is_challenge_hinglish": false,
    "is_challenge_long_lag": false
  },
  
  "metadata": {
    "corpus": "fleurs_hindi",
    "speaker_id": "spk_0142",
    "synthetic": false,
    "cmi": 0.0,
    "richness_score": 2
  }
}
```

---

## 6. Execution Pipeline

When the target repository is specified:
1. **Join Phase**: Reads metadata from `samplergugu/sarvam-checkpoint-ft-pairs` and `team2-2-59/sarvam-midterm-dataset` on `id` in memory (~150 MB).
2. **Grouping & Stratification**: Runs greedy constrained bin-packing on atomic `group_id`s to satisfy the 92 / 3 / 5 target hour and clip quotas across both Real and Synthetic streams.
3. **Assertion & Verification**:
   - Asserts total records $= 40,732$.
   - Asserts zero group overlap between splits ($\text{Train} \cap \text{Val} \cap \text{Test} = \emptyset$).
   - Asserts zero synthetic clips in `test_real.jsonl`.
   - Asserts train ratio is within $[91.8\%, 92.2\%]$, val within $[2.8\%, 3.2\%]$, test within $[4.8\%, 5.2\%]$.
4. **Push**: Uploads the split files (`splits/train.jsonl`, `splits/val.jsonl`, `splits/val_real.jsonl`, `splits/val_synthetic.jsonl`, `splits/test_real.jsonl`, `splits/test_synthetic.jsonl`, and `challenges/*.jsonl`) directly to your new Hugging Face repository.
