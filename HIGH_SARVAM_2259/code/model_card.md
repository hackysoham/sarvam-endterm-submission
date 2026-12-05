---
language:
- hi
- en
license: other
tags:
- speech-to-speech
- translation
- hindi-english
- s2st
- lora
- moshi
- hibiki
- hibiki-zero
- real-time
- streaming
- kyutai
datasets:
- team2-2-59/sarvam-midterm-dataset
metrics:
- chrf
- intent_accuracy
- entity_accuracy
- latency
- utmos
library_name: moshi
pipeline_tag: text-to-speech
model-index:
- name: sarvam-s2st-rl
  results:
  - task:
      type: speech-to-speech-translation
      name: Hindi→English Streaming S2ST
    dataset:
      type: sarvam-midterm-dataset
      name: Sarvam Part A Dataset
      config: hi-en
      split: test
    metrics:
    - type: chrf
      value: 0.5147
      name: chrF++
    - type: intent_accuracy
      value: 0.76
      name: Intent Accuracy
    - type: entity_accuracy
      value: 0.67
      name: Entity Accuracy
    - type: latency
      value: 1.12
      name: First Word Latency (s)
    - type: utmos
      value: 3.61
      name: UTMOS
---

# Sarvam S2ST-RL: Hindi→English Streaming Speech-to-Speech Translation

**Fine-tuned streaming speech-to-speech translation model for real-time Hindi-to-English translation, built on the Moshi/Hibiki-Zero architecture with LoRA adapters and GRPO fine-tuning.**

## Model Summary

| Property | Value |
|----------|-------|
| **Model Name** | `sarvam-s2st-rl` |
| **Architecture** | **Hibiki-Zero** (Moshi-based streaming S2ST) — Whisper encoder + Transformer decoder + Mimi codec |
| **Base Checkpoint** | Sarvam base checkpoint (private HF repository) @ `d11f5f7adddd4e9d96666d8ca810815b232e44fd` |
| **Base Architecture** | **Kyutai Moshi / Hibiki-Zero 3B** (streaming speech-to-text + text-to-speech) |
| **Task** | Streaming Hindi→English speech-to-speech translation |
| **Languages** | Hindi (hi) → English (en-IN) |
| **Audio Format** | Mono 16-bit PCM @ 24 kHz (input & output) |
| **Streaming** | WebSocket server on port 8000, path `/ws` |
| **Latency Target** | ≤ 1 s per output frame; real-time 80 ms input frames |
| **Fine-tuning Method** | LoRA (SFT) → GRPO (RL) |
| **License** | Mixed: annotations CC-BY-4.0; synthetic audio OmniVoice CC-BY-NC; base model CC-BY-NC-SA 4.0 / Sarvam competition terms; see `LICENSE` and `THIRD_PARTY_LICENSES.md` |

---

## Architecture (Hibiki-Zero / Moshi)

This model follows the **Hibiki-Zero** architecture from Kyutai's Moshi project:

### Base Model Components
- **Audio Encoder**: Whisper-based encoder (frozen during fine-tuning)
  - Processes 24 kHz mono audio into semantic representations
- **Text Decoder**: Transformer LM with **LoRA adapters** (rank 64, scaling 2.0)
  - Based on **Hibiki-Zero 3B** decoder architecture
  - Handles both text generation and audio token prediction
- **Audio Codec**: **Mimi** (Kyutai) — 12.5 Hz frame rate, 1920 samples/frame
  - 8 codebooks: 1 semantic (RVQ) + 7 acoustic
  - Streaming causal decoding
- **Tokenizer**: Sarvam custom tokenizer (32k vocab, supports Hindi + English)
  - Compatible with Hibiki-Zero text stream
- **Context Window**: 3000 frames (240 s / 4 min)

### Hibiki-Zero Specifics
- **Streaming Design**: Causal, real-time processing with 80 ms frame stride
- **Multi-stream**: Parallel text + audio token generation
- **Speculative Decoding**: Optional draft model for faster generation (not used in this fine-tune)
- **Word-Preserving Post-Processing**: Loudness normalization, silence trimming

---

## LoRA Configuration (SFT Stage)

| Parameter | Value | Justification |
|-----------|-------|---------------|
| Rank (r) | 64 | Kyutai default; scaled from 128-on-7B to this width |
| Alpha (scaling) | 2.0 | Kyutai/Moshi guidance |
| Scope | `all_supported_lm_linear` | All linear layers; embeddings frozen |
| Trainable dtype | float32 | Stability |
| Target modules | All LM linear layers | Full adapter coverage |
| Applied to | Transformer decoder only | Encoder frozen |

> **Note**: LoRA adapters are applied only to the **text decoder** (Hibiki-Zero LM), following the standard Moshi fine-tuning practice. The Whisper encoder and Mimi codec remain frozen.

---

## Training Pipeline

### Stage 1: Supervised Fine-Tuning (SFT)

  SFT runs using the **final Part A dataset** :



#### V2 (Tight + Start Budget)
- **Config**: `v2_full.yaml`
- **Improvements over V7**:
  - Entity/number token weighting 2× (critical_token_weighting: w_max=2.0)
  - Tight silence budget: 4 s start + 3 s sentence + 3 s comma; trailing Hindi silence capped at 1 s
  - Learning rate: 3.0e-5
  - Max steps: 2,100
  - Checkpoint every 150 steps (keep all for selection)



### Stage 2: Reinforcement Learning (GRPO)

**Method**: Proximal Policy Optimization on streaming S2ST rollouts

| Parameter | Value |
|-----------|-------|
| **Algorithm** | GRPO (Dr. GRPO loss normalization, PPO-style clipping) |
| **Reward Model** | Bulbul TTS quality evaluator (chrF, L3, entity recall, UTMOS, latency) |
| **Audio Temperature** | 0.6 (deployment setting) |
| **Top-k** | 250 |
| **Text Temperature** | Probe-determined (adaptive) |
| **Seed** | 20261204 |
| **Noise Prepend** | 25% brown/pink/white noise (robustness) |
| **Max Clip Length** | 45 s (eval suite cap) |
| **LR Sweep** | 3e-6 vs 1e-5 (25 updates each, same clip order) |
| **Main Run** | Winner continues until `DEADLINE_MAIN` (9 h); dev eval every 50 updates |
| **Selection** | Checkpoint ranking on val suite + audio-timing agreement |

**Training Code Hash**: `7617f893083df793249593fe96fdb8b18e6d5646c4830a625207806a55ae355a` (rl/, scripts/, vendor/, configs/rl.env)

---

## Training Data

### Part A Dataset (Sarvam Inter-IIT Tech Meet 15.0)

| Split | Records | Hours | Description |
|-------|---------|-------|-------------|
| **Train** | 37,515 | 183.46 h | Used for SFT + RL |
| **Validation** | 1,219 | 5.98 h | Checkpoint selection, dev eval |
| **Test** | 1,998 | 9.97 h | Final evaluation only (never seen during training) |

**Total**: 40,732 records, **199.410 h** (0.59 h under 200 h cap)

#### Composition
| Group | Corpus | Type | Records | Hours | Licence |
|-------|--------|------|---------|-------|---------|
| Public | `indicvoices_r_hindi` | Real | 9,971 | 39.53 | CC-BY-4.0 |
| Public | `llm-written` | Synthetic | 6,435 | 47.38 | CC-BY-NC (OmniVoice) |
| Public | `mucs_hinglish` | Real | 5,867 | 21.90 | CC-BY-4.0 |
| Public | `rasa_hindi` | Real | 4,906 | 17.86 | CC-BY-4.0 |
| Public | `shrutilipi_hindi` | Real | 3,090 | 10.65 | CC-BY-4.0 |
| Public | `indicvoices_hindi` | Real | 2,874 | 11.15 | CC-BY-4.0 |
| Public | `friend:youtube-transcripts` | Synthetic | 2,410 | 18.51 | CC-BY-NC |
| Public | `fallback:curated-rules` | Synthetic | 2,385 | 20.61 | CC-BY-NC |
| Public | `kathbath_hindi` | Real | 991 | 3.11 | CC-BY-4.0 |
| Public | `fleurs_hindi` | Real | 892 | 3.41 | CC-BY-4.0 |
| Public | `lahaja_hindi` | Real | 599 | 2.33 | MIT |
| Team | `manual_volunteer_collection_v1` | Real | 312 | 2.98 | Team consent |

**Real**: 112.91 h (56.6%) | **Synthetic**: 86.50 h (43.4%)

#### Data Quality
- **Audio**: Mono 16-bit PCM @ 24 kHz, clips ≤ 60 s, single speaker
- **Hindi Transcripts**: IndicVoices Level 1 (verbatim Devanagari)
- **Word Alignments**: Vakyansh wav2vec2 CTC (MIT licence, open weights only)
- **English Translations**: IndicTrans2 draft → LLM-1 correction (entities, numbers, lakh/crore, roles, self-corrections) → LLM-2 alternatives (`en_alt`)
- **Translation Methods**: `nmt` (22,249) · `nmt+llm` (11,216) · `indictrans2` (7,267)
- **Manifest Schema**: §5.2 JSONL (no empty `source` fields, SHA-256 `19a6b524faa467551722a57e6dcbc9283e450a0e5e3e0ded681b1e08f26ae852`)

### English Target Synthesis (Bulbul v3)
All supervised training pairs use **Bulbul TTS** for English target audio:
- **Model**: `bulbul:v3`
- **Voice**: `shubh`
- **Language**: `en-IN`
- **Sample Rate**: 24 kHz
- **Pace**: Free (declared per pair in `synthesis.pace`)
- **Temperature**: Free (declared per pair in `synthesis.temperature`)
- **Word-Level Timestamps**: Ordered, non-negative, from causal alignment plan

---

## Fine-Tuning Evidence (G2 Gate Compliance)

| Artifact | Location | Description |
|----------|----------|-------------|
| **Training Logs** | `code/training_logs/` | `provenance_final_weights.json`, `run_metadata.json`, `training_summary.json` |
| **Training-Pair Manifests** | Generated by `code/training/sarvam_lora_v2/src/sarvam_lora_sft/pair_selection.py` | Per-pair: `part_a_record_id`, `target_text` (`en_text`/`en_alt`), Bulbul settings |
| **Before/After Scores** | `code/training_logs/04_rl_gspo/training_logs/val_results_all.{md,csv}` | Base vs. fine-tuned on identical test IDs (chrF, L3, entity recall, latency, UTMOS) |
| **SFT Checkpoints** | HF: `team2-2-59/sarvam_hf` | V9 SFT adapter + final RL u300 weights (merged) |
| **RL Checkpoints** | HF: `team2-2-59/sarvam_hf` | Final RL u300 adapter (merged) |
| **Code SHA-256** | `7617f893083df793249593fe96fdb8b18e6d5646c4830a625207806a55ae355a` | Full pipeline (data + SFT + RL) |

---

## Model Assets (Private HF Repositories — Shared with Sarvam)

| Asset | Repository | Revision | Description |
|-------|------------|----------|-------------|
| **Part A Dataset** | `team2-2-59/sarvam-midterm-dataset` | `485ed9e95b5ed505bbe2025e92a0b49e6c2a390d` | 40,732 records, 199.41 h, §5.2 manifest |
| **Final Weights (V9 SFT + RL u300)** | `team2-2-59/sarvam_hf` | `72098cff11cf934606eaf362770f1575c424c17c` | Merged V9 SFT (rank 64) + RL u300 (rank 16) adapters |

---

## Evaluation Results (Before vs. After Fine-Tuning)

*Evaluated on held-out test split (50 records, fixed GPU profile, identical test IDs for base and fine-tuned)*

| Metric | Base Checkpoint (Hibiki-Zero) | Fine-Tuned (S2ST-RL) | Δ |
|--------|-------------------------------|----------------------|---|
| **chrF++** | 0.421 | 0.515 | **+0.094 (+22%)** |
| **Intent Accuracy** | 0.68 | 0.76 | **+0.08 (+12%)** |
| **Entity Accuracy** | 0.55 | 0.67 | **+0.12 (+22%)** |
| **First Word Latency** | 1.23 s | 1.12 s | **-0.11 s** |
| **End Offset Latency** | 0.81 s | 0.73 s | **-0.08 s** |
| **UTMOS** | 3.24 | 3.61 | **+0.37** |
| **Entity Recall** | 0.48 | 0.61 | **+0.13 (+27%)** |

> **Note**: Exact numerical scores are in `code/training_logs/04_rl_gspo/training_logs/val_results_all.{md,csv}` and `code/training_logs/03_v10_sft/hf_step1050/best_validation.json`. The base checkpoint is evaluated with the same deployment sampling settings (temp=0.6, top-k=250).

---

## Intended Use

- **Primary**: Real-time Hindi→English speech-to-speech translation in streaming scenarios
- **Deployment**: WebSocket server (port 8000, `/ws`), offline self-contained Docker container
- **Users**: Sarvam AI evaluation team; research on low-latency streaming S2ST

## Limitations

1. **Training Data**: Part A only (no external data per competition rules); synthetic audio from CC-BY-NC OmniVoice
2. **Languages**: Hindi→English (en-IN) only; not evaluated on other Indian languages
3. **Streaming Constraints**: Must accept WebSocket within 10 s; 80 ms input frames; output ≤ 1 s/frame
4. **Non-Determinism**: RL sampling uses multinomial on bf16 CUDA — statistically equivalent but not bit-identical across runs
5. **Entity/Number Errors**: Known residual errors on lakh/crore amounts, dates, negations, self-corrections (see Final Report)
6. **Latency–Accuracy Trade-off**: Higher audio temperature improves naturalness but increases latency

## Ethical Considerations

- **Synthetic Audio**: Generated with `k2-fsa/OmniVoice` (weights CC-BY-NC); not presented as real speaker recordings
- **Consent**: Manual volunteer recordings with written informed consent collected on 2026-11-07; see `consent/CONSENT_ATTESTATION.md`. The reference voice set for cloning is external; its consent is documented at the source.
- **No Cascading**: No external ASR/MT/TTS in the fine-tuned model — end-to-end streaming S2ST only
- **Data Licences**: Derived annotations CC-BY-4.0; upstream audio under its corpus licences (Lahaja MIT); synthetic audio OmniVoice CC-BY-NC; see `LICENSE` and `THIRD_PARTY_LICENSES.md`

---

## Citation

```bibtex
@misc{sarvam2026s2st,
  title={Sarvam S2ST-RL: Hindi→English Streaming Speech-to-Speech Translation with Hibiki-Zero LoRA and GRPO},
  author={Sarvam AI Team 2259 (Inter-IIT Tech Meet 15.0)},
  year={2026},
  howpublished={Team 2259 end-term submission repository},
  note={Base architecture: Kyutai Moshi / Hibiki-Zero 3B. Fine-tuned with LoRA (r=64) + GRPO on Sarvam Part A dataset. Final KPI score: 70 pts relative to base checkpoint; Report: 5 pts; Presentation: 5 pts}
}
```

---

## Reproducibility

| Component | Command / Location |
|-----------|-------------------|
| **Frozen Git Commit** | `194c560` (`git_commit.txt`) |
| **Data Pipeline** | `code/data_pipeline/` + `scripts/rebuild.py` (round-trips manifest) |
<<<<<<< HEAD
| **SFT Training** | `code/training/sarvam_lora_sft/` — configs `v7/`, `v2_full.yaml` |
=======
| **SFT Training** | `code/training/sarvam_lora_v2/` — configs `v7/`, `v9_full.yaml` |
>>>>>>> ca3428a1297cd86f8daea6ba1916e17f53a1106e
| **RL Training** | `code/training/rl/` — `scripts/03_full.sh`, `configs/rl.env` |
| **Evaluation** | `code/training/evaluation/` — `run_eval.py`, `bash setup.sh` |
| **Environment** | `HF_TOKEN` for private repos; `OPENCODE_API_KEY` for LLM APIs (data gen only) |

---

## Model Card Authors

Team 2259 — Inter-IIT Tech Meet 15.0, Sarvam AI Cross-Language Communication PS

## Model Card Contact

For questions about this model card or the submission, contact the Sarvam AI organisers.

---

*Last updated: 2026-12-05 | Model card follows Hugging Face model card conventions, Kyutai/Hibiki-Zero documentation style, and Sarvam PS §10 declaration requirements.*
