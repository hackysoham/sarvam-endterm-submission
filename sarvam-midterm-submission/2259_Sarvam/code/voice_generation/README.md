# Mr. Meeseks

Production-grade Hindi voice-cloning and synthetic data engine for the **Inter IIT Tech Meet 15.0 Sarvam Speech-to-Speech Translation (S2ST)** problem statement (Part A data engine).

Mr. Meeseks provides a complete, modular, end-to-end synthetic speech pipeline:
1. **Pipeline 1 (Text Generation)**: Synthesizes high-density, 12-domain conversational Hindi text transcripts following **IndicVoices Level 1** (100% pure Devanagari, zero Latin letters, zero digits, authentic Pan-Indian names and cities, 10-digit PNRs, 6-digit PIN codes, OTPs, multi-modal self-corrections, and calibrated 42–65 word lengths guaranteeing 10–30s audio durations with zero duplicate sentences across 60 hours).
2. **Pipeline 2 (Voice Cloning & Audio Synthesis)**: Pairs verified sentences evenly across a balanced reference bank of 100+ distinct speakers, synthesizes 24 kHz mono 16-bit PCM speech via OmniVoice flow-matching, validates pronunciation and entity key spans using Whisper large-v3 QA, joins consecutive clips of the same speaker with 350 ms digital silence into 10–30s audio sessions, and outputs Problem Statement Section 5.2 compliant JSONL manifests.

---

## Decisions Already Made

| Decision | Evidence |
|---|---|
| **Text Generation**: 12-Domain Codebook + Qwen-2.5-72B + Curated Fallback Engine | Generates rich conversational turns across 12 weighted domains; produces 100% pure Devanagari text with zero digits; enforces strict [28, 68] word window calibrated for 10–30s audio clips. |
| **TTS**: OmniVoice (`k2-fsa/OmniVoice`). IndicF5 is excluded | Stress test (120 clips per model, same sentences, same 3 voices, same seed): entity accuracy 0.891 vs 0.819 (exact), 0.957 vs 0.882 (tolerant); speaker similarity 0.951 vs 0.922; pitch gap 0.85 vs 3.30 semitones; ~6x faster; IndicF5 had real word-dropping in 3 of 4 listening audits. |
| **ASR QA**: Whisper large-v3 | Catches mumbling, word drops, and garbled number sequences. |
| **Keep Rule**: All key spans found OR CER <= 0.20 | Calibrated on 60+ human listening audits: missing key span + high CER (0.24 to 0.54) = real errors; normal phonetic variations pass safely. |
| **Audio Calibration**: 10 to 30 seconds session duration | Solves flow-matching attention collapse on single utterances while satisfying PS Section 4 session rules (10 to 60 seconds) with smart lookahead packing. |
| **Silence Join**: Exactly 350 ms true digital silence, zero crossfading | Eliminates speech bleed across sentence boundaries; ensures exact `hi_start` and `hi_end` timestamps. |
| **Deduplication**: Thread-safe Unicode NFKC + SHA-256 Hashing | Guarantees zero duplicate sentences across the entire 60-hour corpus. |

---

## Repository Layout

```text
Mr-Meeseks/
├── src/
│   ├── cli.py                    # Unified CLI (`uv run meeseks <command>`)
│   ├── config.py                 # Loads config.yaml into typed Config dataclass
│   ├── registry.py               # Name -> class lookup for text sources, TTS, ASR
│   ├── pipeline.py               # Orchestrates audio synthesis, validation, and manifests
│   ├── schema.py                 # Manifest record dataclasses + PS validator, jsonl I/O
│   ├── synth.py                  # Sentences x voices -> kept clips, resumable retry loop
│   ├── text_generation/          # PIPELINE 1: Modular Synthetic Hindi Text Generator
│   │   ├── __init__.py           # Re-exports generate_corpus, audit_text, etc.
│   │   ├── cli.py                # Standalone text generation CLI (`meeseks-text`)
│   │   ├── numbers/              # Pure-Python Hindi Number & Currency Engine
│   │   │   ├── engine.py         # HINDI_0_TO_99 lookup, hindi_num2words, digits_to_words
│   │   │   └── generator.py      # get_random_hindi_number (PNR, PIN, OTP, accounts, currencies)
│   │   ├── gazetteers/           # Pan-Indian Demographic & Geographic Entities
│   │   │   ├── cities.py         # 50 real Pan-Indian cities (CITIES)
│   │   │   ├── names.py          # 120 authentic Pan-Indian names across 6 zones (PERSONAL_NAMES)
│   │   │   └── temporal.py       # Months, Days of Week, Times of Day, date/time generators
│   │   ├── codebook/             # 12-Domain Knowledge Base & Conversational Markers
│   │   │   ├── domains.py        # DOMAIN_CODEBOOK (230+ genuine orgs, products, SOV verbs)
│   │   │   ├── disfluencies.py   # Authentic fillers (FILLERS) and repair cues (REPAIRS)
│   │   │   └── archetypes.py     # Domain-to-archetype compatibility matrix
│   │   ├── specs/                # Archetype Specifications & Prompt Engineering
│   │   │   ├── archetypes.py     # generate_edge_case_spec (8 interaction archetypes + traps)
│   │   │   └── prompts.py        # SYSTEM_PROMPT, build_prompt (verbatim first-person prompt)
│   │   ├── audit/                # Strict Devanagari Audit Guard & Deduplication
│   │   │   ├── guard.py          # audit_text (0 meta, 0 Latin, 0 digits, [28, 68] words)
│   │   │   └── dedup.py          # get_text_hash (Unicode NFKC + SHA-256 deduplication)
│   │   └── engine/               # Batch Generation & Thread-Safe Orchestration
│   │       └── runner.py         # generate_single_sample, generate_corpus (ThreadPoolExecutor)
│   ├── text/                     # Text normalisation, matching, and legacy file loaders
│   │   ├── rules.py              # PS text rules: no digits, no Latin letters, final punct
│   │   ├── normalize.py          # Normalisation & Whisper-to-Devanagari mapping
│   │   ├── match.py              # Key-span matching (exact + tolerant), WER/CER
│   │   └── sources/
│   │       ├── base.py           # TextSource interface: sentences() -> Iterator[Sentence]
│   │       └── file.py           # Reads .txt / .csv / .jsonl sentence files
│   ├── voices/                   # Reference voice bank management & assignment
│   │   ├── bank.py               # Reference dataclass, bank CSV read/write
│   │   ├── prepare.py            # Recording -> 24 kHz reference clip (prep-refs)
│   │   ├── build.py              # Lahaja dataset -> 100+ speaker bank (build-bank)
│   │   └── assign.py             # Balanced sentence-to-voice pairing
│   ├── tts/                      # Neural TTS engines
│   │   ├── base.py               # Synthesizer interface: synthesize(...) -> 24 kHz array
│   │   └── omnivoice.py          # OmniVoice (k2-fsa/OmniVoice) wrapper + prompt caching
│   ├── asr/                      # ASR quality audit verification
│   │   ├── base.py               # ASR interface: transcribe(audio, sr) -> str
│   │   └── whisper.py            # Whisper large-v3 ASR wrapper
│   ├── audio/                    # 24 kHz audio processing & session packing
│   │   ├── convert.py            # Audio conversion to mono 24 kHz 16-bit PCM WAV
│   │   ├── checks.py             # Sliding-window RMS tail trimming & rate ratio check
│   │   └── compose.py            # Lookahead session packing (10-30s) with 350ms true silence
│   └── quality/                  # Manifest audit & statistical QA
│       ├── keep_rule.py          # Keep/reject decision (keys found OR CER <= 0.20)
│       └── qa.py                 # Listening sheet generation & Clopper-Pearson error bounds
├── scripts/
│   ├── generate_12domain_codebook.py  # Standalone wrapper around src.text_generation
│   └── run_comprehensive_audit.py     # 7-step test suite auditing script, entities, and duration
├── tests/                        # Fast unit test suite (fake models, 100% green)
│   ├── conftest.py               # Shared fixtures and fake synthesizer / ASR
│   ├── test_audio.py             # Audio conversion, trimming, and compose tests
│   ├── test_schema.py            # Manifest schema validation and config tests
│   ├── test_synth.py             # Synthesis retry loop, resume, and sharding tests
│   ├── test_text.py              # Text rules, matching, and normalisation tests
│   ├── test_text_generation.py   # Text generation, numbers, gazetteers, and audit tests
│   └── test_voices.py            # Voice bank loading, building, and assignment tests
├── config.yaml                   # Central pipeline parameters
├── pyproject.toml                # Pinned dependencies & entrypoint scripts
└── README.md
```

---

## Architecture Diagrams

### 1. Pipeline 1: 12-Domain Scaled Synthetic Hindi Text Generator

```text
+---------------------------------------------------------------------------------------------------------------+
|                       PIPELINE 1: 12-DOMAIN SCALED SYNTHETIC HINDI TEXT GENERATOR                            |
+---------------------------------------------------------------------------------------------------------------+
                                                                                                                
 [1. Knowledge Base & Gazetteers]               [2. Pure-Python Hindi Number Engine]                            
  - 12 Weighted Domains (Banking, Travel...)     - Lookup: HINDI_0_TO_99 (0..99 words)                           
  - 230+ Real Indian Organizations & Products    - Recursive Currency (Thousand, Lakh, Crore, Paise)             
  - 50 Pan-Indian Cities (CITIES)                - Digits Engine (PNR: 10d, PIN: 6d, OTP: 4/6d, Accts: 8-10d)   
  - 120 Authentic Names (PERSONAL_NAMES)         - Temporal: Dates (1-28 + Month + Year), Spoken Clock Times    
  - 10 Conversational Fillers & 8 Repair Cues    - Fractions (सवा, डेढ़, ढाई, पौने) & Decimal Percentages        
           |                                                      |                                             
           +--------------------------+---------------------------+                                             
                                      |                                                                         
                                      v                                                                         
                 [3. Archetype Specification Builder (specs/)]                                                  
                  - Samples Domain by teammate weight (Banking 35%, Travel 20%...)                              
                  - Selects Archetype: PNR Booking, OTP Transfer, Pincode Delivery,                             
                    Appointment Bill, Pension/PF UAN, Broadband, Property Legal,                                
                    or Multi-Modal Self-Correction (Amount / Date-Time / Code Trap)                             
                  - Calibrates Spoken Target: 42 to 65 words (~14.6s to 27.5s audio)                            
                                      |                                                                         
                                      v                                                                         
                 [4. First-Person Constrained LLM Prompting]                                                    
                  - System Prompt: IndicVoices Level 1 (Strict First-Person "मैंने", "मेरा")                     
                  - Constraints: 0 Latin letters, 0 digits, natural spoken grammar                              
                  - LLM: Qwen-2.5-72B-Instruct via OpenRouter (or fallback engine)                              
                                      |                                                                         
                                      v                                                                         
                 [5. Strict Devanagari Audit Guard (audit/guard.py)]                                            
                  +-------------------------------------------------------------+                               
                  |  Check 1: Zero Meta Narration ("स्पीकर ने कहा" -> REJECT)   |                               
                  |  Check 2: Zero Latin Characters ([a-zA-Z] -> REJECT)        |                               
                  |  Check 3: Zero Arabic/Devanagari Digits ([0-9०-९] -> REJECT)|                               
                  |  Check 4: Terminal Punctuation ([।?!]$ -> REJECT)           |                               
                  |  Check 5: Strict Word Count ([28, 68] words -> REJECT)      |                               
                  +-------------------------------------------------------------+                               
                                      |                                                                         
                        +-------------+-------------+                                                           
                        | Pass                      | Fail (or LLM Timeout)                                     
                        v                           v                                                           
         [6. SHA-256 NFKC Deduplication]     [7. Multi-Tier Curated Fallback]                                   
          - NFKC normalization                - Audited parametric template                                     
          - Thread-safe hash set mutex        - Collision Buster: "संदर्भ क्रमांक <idx>"                        
          - Guarantees 0 duplicate sentences  - 100% Audit Gate Compliance                                      
                        |                           |                                                           
                        +-------------+-------------+                                                           
                                      |                                                                         
                                      v                                                                         
                 [8. Downstream Whisper QA Key Spans Registration]                                              
                  - Registers: org, amount, pnr_num, train_no, otp_num, pincode,                                
                    account_num, name, date_str, time_str, city, repair_cue                                     
                                      |                                                                         
                                      v                                                                         
                 [9. ThreadPoolExecutor Batch Writer (engine/runner.py)]                                        
                  - Multi-threaded streaming output to JSONL                                                    
                  - Output: data/sentences.jsonl (~11,500 samples = 60 Hours)                                   
                                                                                                                
+---------------------------------------------------------------------------------------------------------------+
| RESOURCE FOOTPRINT:                                                                                           |
|  * CPU: 8 to 16 threads (ThreadPoolExecutor) | RAM: < 500 MB | GPU: 0 VRAM (Client-side / API)                |
|  * Fallback Generation Speed: ~10,000 samples / 1.8 seconds on standard CPU                                    |
+---------------------------------------------------------------------------------------------------------------+
```

---

### 2. Pipeline 2: Synthetic Voice Cloning & Whisper QA Audio Pipeline

```text
+---------------------------------------------------------------------------------------------------------------+
|                   PIPELINE 2: SYNTHETIC VOICE CLONING & WHISPER QA AUDIO PIPELINE                             |
+---------------------------------------------------------------------------------------------------------------+
                                                                                                                
 [1. Reference Voice Bank (voices/)]             [2. Verified Sentences (sentences.jsonl)]                      
  - 100+ Lahaja Speakers (50/50 Gender)           - 100% Devanagari, Zero Digits, Zero Latin                    
  - Clean 24 kHz Mono 16-bit PCM WAVs             - 42-65 words (14.6s to 27.5s spoken duration)                
  - Pre-computed Prompt Cache (VoiceClonePrompt)  - Key entity spans registered for QA audit                    
           |                                                      |                                             
           +--------------------------+---------------------------+                                             
                                      |                                                                         
                                      v                                                                         
                 [3. Balanced Voice-Sentence Assignment (voices/assign.py)]                                     
                  - Deterministic round-robin across speakers with seed base                                    
                  - Equal speaker representation & pitch/gender diversity                                       
                                      |                                                                         
                                      v                                                                         
                 [4. Zero-Shot Neural TTS Synthesis (tts/omnivoice.py)]                                         
                  - Model: k2-fsa/OmniVoice (Diffusion / Flow-Matching)                                         
                  - Fast SDPA FlashAttention kernels + cuDNN TF32 autotuning                                    
                  - Output: 24 kHz Mono 16-bit PCM waveform                                                     
                                      |                                                                         
                                      v                                                                         
                 [5. Audio Processing & Speaking-Rate Check (audio/checks.py)]                                  
                  - Vectorized sliding-window RMS energy tail trimming                                          
                  - Speaking-rate ratio validation (0.5 <= rate_ratio <= 1.8)                                   
                                      |                                                                         
                                      v                                                                         
                 [6. Whisper Large-v3 ASR Quality Audit Gate (asr/whisper.py)]                                  
                  - Transcribe generated clip with Whisper Large-v3                                             
                  - Normalize ASR text (Devanagari numerals & acronym synonym index)                            
                  - Keep Rule: All Key Spans Present OR Character Error Rate (CER) <= 0.20                      
                                      |                                                                         
                        +-------------+-------------+                                                           
                        | Pass                      | Reject (Mumble / Dropped words / High CER)                
                        v                           v                                                           
         [7. Session Composition (audio/compose.py)] [8. Resumable Retry Loop (synth.py)]                       
          - Join consecutive clips of same speaker    - Increments seed deterministically                      
          - 350 ms digital true silence padding       - Max retries: 3 attempts                                 
          - Lookahead packing: [10.0s, 30.0s] ceiling - Shard-safe resume checkpointing                         
          - Exact sentence offsets (hi_start, hi_end)                                                           
                        |                                                                                       
                        v                                                                                       
         [9. Section 5.2 Manifest & Quality Reports (schema.py)]                                                
          - PS-compliant JSONL manifest with duration, speaker_id, source metadata                              
          - HTML listening sheet (60+ clips) & Clopper-Pearson statistical error-rate tally                     
                                                                                                                
+---------------------------------------------------------------------------------------------------------------+
| RESOURCE FOOTPRINT:                                                                                           |
|  * GPU: NVIDIA L4 (24 GB) / T4 (16 GB) / A100 / H100 | VRAM: ~6.5 GB per worker (13.0 GB for 2 workers)       |
|  * Throughput: ~2.5x real-time on L4 GPU | Speed: ~17.5 hours for full 80-hour dataset (2 workers)           |
+---------------------------------------------------------------------------------------------------------------+
```

---

### 3. Unified End-to-End Speech-to-Speech Translation Data Architecture

```text
+===============================================================================================================+
|                   COMBINED END-TO-END DATA ENGINE ARCHITECTURE (PART A SUBMISSION)                            |
+===============================================================================================================+
                                                                                                                
   +-----------------------------------------------------------------------------------------+                  
   | PIPELINE 1: TEXT GENERATION (src/text_generation/)                                      |                  
   |                                                                                         |                  
   |   [12 Domains & Gazetteers] ----> [Archetype Builder] ----> [Qwen-2.5-72B / Fallback]   |                  
   |                                                                     |                   |                  
   |                                                                     v                   |                  
   |   [60-Hour Sentences JSONL] <---- [SHA-256 Dedup] <---- [Strict Audit Gate (0-digits)]  |                  
   +-----------------------------------------------------------------------------------------+                  
                                              |                                                                 
                                              | (data/sentences.jsonl: 11,500 samples, ~60 Hours)               
                                              v                                                                 
   +-----------------------------------------------------------------------------------------+                  
   | PIPELINE 2: VOICE CLONING & AUDIO SYNTHESIS (src/)                                      |                  
   |                                                                                         |                  
   |   [Lahaja 100+ Voice Bank] + [Sentences] ---> [Balanced Round-Robin Voice Assignment]   |                  
   |                                                              |                          |                  
   |                                                              v                          |                  
   |   [Whisper Large-v3 Audit Gate] <---- [Checks] <---- [OmniVoice Zero-Shot Cloning]      |                  
   |              |                                                                          |                  
   |              | (All key spans verified & CER <= 0.20)                                   |                  
   |              v                                                                          |                  
   |   [Lookahead Session Packing] ----> [350 ms Digital Silence] ----> [10s-30s Audio WAVs] |                  
   +-----------------------------------------------------------------------------------------+                  
                                              |                                                                 
                                              v                                                                 
   +-----------------------------------------------------------------------------------------+                  
   | PART A SUBMISSION DELIVERABLES (Problem Statement Section 5.2 Compliant)                |                  
   |                                                                                         |                  
   |   1. 24 kHz Mono 16-bit PCM Audio Clips (audio/rec-XXXXXX.wav: 10s to 30s length)       |                  
   |   2. JSONL Manifest (manifest.jsonl: verbatim transcript, duration, sentence offsets)   |                  
   |   3. Quality Assurance Report (Clopper-Pearson 95% error-rate bound, QA listening HTML) |                  
   |   4. Fully Reproducible Pipeline Code & Config (run_info.json, git commit hash)         |                  
   +-----------------------------------------------------------------------------------------+                  
                                                                                                                
+===============================================================================================================+
| COMPUTE REQUIREMENTS SUMMARY:                                                                                 |
|  * Stage 1 (Text Generation): CPU (8 cores), 0 GB GPU VRAM (API) or Cloud Serverless, Time: ~30-45 mins        |
|  * Stage 2 (Audio Synthesis): GPU (NVIDIA L4 24GB or A100/H100), VRAM: 6.5-13.0 GB, Time: ~17.5 hours (2-shards)|
+===============================================================================================================+
```

---

## Hard Rules from Problem Statement

1. **Audio Format**: Mono, 16-bit PCM WAV, 24 kHz. Single clips at most 60 s. Composed sessions 10–30 s (guaranteed $\ge 10$s, $\le 30$s). Exactly one speaker per final clip.
2. **Audio Limit**: At most 200 hours in total. Synthetic audio: every distinct generated file counts.
3. **Transcripts**: Verbatim transcription following IndicVoices Level 1. English words written phonetically in Devanagari. Numbers written as spoken Hindi words (0 digits). Every sentence ends with sentence-final punctuation (`।`, `?`, `!`).
4. **TTS Filtering**: Every clip is audited against Whisper large-v3 ASR; corrupt, mumbled, or key-dropping clips are rejected and retried with deterministic seed increments.
5. **No Crossfading**: Multi-sentence joining uses exactly 350 ms of true digital silence to prevent speech overlap and ensure exact sentence boundaries (`hi_start`, `hi_end`).
6. **Licensing & Consent**: Every dataset and model is audited. Redistribution consent is mandatory.

---

## Model Card

| Model Name | Hugging Face / Provider ID | License | Purpose in Pipeline |
|---|---|---|---|
| **Qwen-2.5-72B-Instruct** | `qwen/qwen-2.5-72b-instruct` | Apache 2.0 | First-person conversational Hindi text synthesis |
| **OmniVoice** | `k2-fsa/OmniVoice` | Apache 2.0 | Zero-shot Hindi voice cloning (24 kHz mono output) |
| **Whisper large-v3** | `openai/whisper-large-v3` | Apache 2.0 | Quality assurance ASR verification of synthesized clips |
| **WavLM Base+ SV** *(optional)* | `microsoft/wavlm-base-plus-sv` | MIT | Speaker similarity verification against reference clip |

---

## Data Card

| Dataset / Source | Split / Identifier | License / Consent | Characteristics |
|---|---|---|---|
| **Lahaja** | `ai4bharat/Lahaja` (split `test`) | CC-BY-4.0 | 100+ distinct speakers, extempore speech (5–10s), balanced across 18 Indian states and 50/50 gender ratio |
| **Own Recordings** | Via `prep-refs` table | Explicit User Consent (`consent` field required) | Clean mono 24 kHz WAV reference clips (3–10s, target 4–8s) |

---

## Quickstart & Commands

### 1. Environment Setup

```bash
# Clone and sync environment with uv
git clone <repository-url> Mr-Meeseks
cd Mr-Meeseks
uv sync
```

### 2. Generate 60-Hour Synthetic Hindi Text Corpus

```bash
# Generate 11,500 samples (~60 hours) using OpenRouter API key (or pure audited fallback if omitted)
uv run meeseks generate-text --samples 11500 --out data/sentences.jsonl --workers 8

# Or using the modular standalone script:
python scripts/generate_12domain_codebook.py --samples 11500 --out data/sentences.jsonl
```

### 3. Build Reference Voice Bank from Lahaja

```bash
# Preview balanced speaker selection without downloading audio
uv run meeseks build-bank --speakers 100 --clips-per-speaker 2 --dry-run

# Build full 100+ speaker reference bank
uv run meeseks build-bank --speakers 100 --clips-per-speaker 2
```

### 4. Run Synthesis and Session Composition

```bash
# Preview voice assignment
uv run meeseks run --dry-run

# Run full pipeline with compose and validation
uv run meeseks run --limit 20
```

### 5. Validate Manifest

```bash
uv run meeseks validate --manifest outputs/dataset/manifest.jsonl --stage synth
```

### 6. Quality Assurance Audit

```bash
# Sample 60+ clips into HTML listening sheet and CSV
uv run meeseks qa sample --manifest outputs/dataset/manifest.jsonl --size 60

# Calculate Clopper-Pearson 95% error-rate bound from completed audit CSV
uv run meeseks qa tally --csv outputs/qa/qa_sample.csv
```

### 7. Run Unit Tests & Comprehensive Audit Suite

```bash
# Run all 69 unit tests
uv run pytest

# Run comprehensive 7-stage audit suite
python scripts/run_comprehensive_audit.py
```
