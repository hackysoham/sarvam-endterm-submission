# Bill Cipher 👁️

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://img.shields.io/badge/tests-77-blue.svg)]()
[![Sarvam Part A Compliant](https://img.shields.io/badge/Sarvam%20Part%20A-100%25%20Verified-success.svg)]()

Production-grade Hindi audio data engine for the **Sarvam AI Inter-IIT Problem Statement (Real-time Hindi → English Speech-to-Speech Translation, Part A)**.

Converts arbitrary raw audio/video into **24 kHz 16-bit mono PCM WAV**, transcribes verbatim spoken Hindi via **IndicTranscribe Core**, computes monotonic token-level forced word alignments via **Vakyansh Wav2Vec2 CTC**, restores neural punctuation via **ai4bharat/Cadence**, and generates incremental monotonic English translations and stylistic candidates via **IndicTrans2**, strictly formatted to the **Section 5.2 JSONL manifest specification**.

---

## 1. Pipeline Architecture

```text
Raw Audio / Video (WAV, MP3, MP4, MPEG, FLAC, M4A, etc.)
                          │
                          ▼
┌────────────────────────────────────────────────────────┐
│  Stage 0: Ingestion & Acoustic Preprocessing           │
│  - Downmix to Mono 16-bit PCM at 24 kHz WAV            │
│  - Anti-phase stereo cancellation protection (r < -0.5)│
│  - Digital silence / noise-floor gating (-45 dBFS)     │
└─────────────────────────┬──────────────────────────────┘
                          │
                          ▼
┌────────────────────────────────────────────────────────┐
│  Stage 1: Hindi ASR (IndicTranscribe Core)             │
│  - Model: bodhan-ai/indic-transcribe-core              │
│  - Conformer-CTC acoustic decoding                     │
│  - RMS energy boundary chunking for audio > 30s        │
└─────────────────────────┬──────────────────────────────┘
                          │
                          ▼
┌────────────────────────────────────────────────────────┐
│  Stage 2: Forced Word Alignment (Vakyansh CTC)         │
│  - Model: Harveenchadha/vakyansh-wav2vec2-hindi-him    │
│  - CTC trellis dynamic programming on raw phonemes     │
│  - Monotonic, non-overlapping (<=50ms) word timestamps │
└─────────────────────────┬──────────────────────────────┘
                          │
                          ▼
┌────────────────────────────────────────────────────────┐
│  Stage 3: Neural Punctuation Restoration (Cadence)     │
│  - Model: ai4bharat/Cadence (SDPA FlashAttention)      │
│  - Restores purna viram (।), commas (,), and (?)       │
│  - Section 3 IndicVoices Level 1 verbatim compliance   │
└─────────────────────────┬──────────────────────────────┘
                          │
                          ▼
┌────────────────────────────────────────────────────────┐
│  Stage 4: Simultaneous Translation (IndicTrans2)       │
│  - Model: ai4bharat/indictrans2-indic-en-1B           │
│  - Monotonic clause ordering for streaming speech      │
│  - Preserves Indian units (lakh, crore) & generates    │
│    diverse stylistic alternatives in en_alt            │
└─────────────────────────┬──────────────────────────────┘
                          │
                          ▼
             Section 5.2 JSONL Manifest Record
```

---

## 2. Sarvam Part A Compliance Checklist

Every record and audio file produced by this repository is verified against §3 Part A and §5.2 using [`scripts/validate_part_a.py`](scripts/validate_part_a.py):

| Item | Requirement (§3 & §5.2) | Implementation in Bill Cipher | Status |
| :--- | :--- | :--- | :---: |
| **Audio Format** | Mono, 16-bit, 24 kHz WAV format; $\le 60\text{s}$; 1 speaker | `sr=24000, ch=1, subtype="PCM_16"`, anti-phase correlation check, $-45\text{ dBFS}$ silence gating | **PASS** |
| **Verbatim Transcript** | IndicVoices Level 1 ("as spoken"); numbers in words; English in Devanagari; ends in `।` / `?` / `!` | `bodhan-ai/indic-transcribe-core` + `src/normalizer.py` + `ai4bharat/Cadence` punctuation | **PASS** |
| **Word Alignment** | Ordered, non-negative, within clip duration, no overlap $>50\text{ ms}$ | `vakyansh-wav2vec2-hindi` CTC trellis dynamic programming with proportional fallback | **PASS** |
| **English Translation** | Monotonic sentence-level targets; retains speaker units (`lakh`, `crore`); alternative candidates | `ai4bharat/indictrans2-indic-en-1B` with monotonic source-order prompt and `en_alt` alternatives | **PASS** |
| **Schema Compliance** | Strict §5.2 JSONL manifest with all mandatory `source` fields non-empty | Validated Pydantic V2 schema (`id`, `audio`, `duration`, `speaker_id`, `source`, `sentences`, `hi_words`) | **PASS** |

---

## 3. Strict Section 5.2 Output Schema

Outputs strictly follow the official Sarvam manifest specification. `hi_text` holds the **verbatim punctuated transcript ending in sentence-final punctuation**, and non-standard fields (`hi_punctuated`, `hi_text_whisper`) are strictly excluded:

```json
{
  "id": "indicvoices_002",
  "audio": "audio/indicvoices_002.wav",
  "duration": 12.35,
  "speaker_id": "spk-indicvoices",
  "source": {
    "corpus": "indicvoices",
    "source_file": "indicvoices_002.wav",
    "start": 0.0,
    "end": 12.35,
    "synthetic": false,
    "model": null,
    "voice": null
  },
  "sentences": [
    {
      "hi_text": "पर अगर मैं वही बात, अगर मैं अपनी बात करूँ, तो मैं इतनी बात नहीं कर पाती। लोगों के बीच में मैं इतनी जल्दी खुल नहीं पाती, तो एक वो चीज़ है जो मेरी बहन में है और मुझ में नहीं है, दूसरी चीज़।",
      "hi_start": 0.0,
      "hi_end": 12.35,
      "en_text": "But if I were to do the same thing, if I talk about myself, then I cannot talk that much among people, I cannot open up that quickly, so that is one thing that is in my sister and not in me, another thing.",
      "en_alt": [
        "But if I do the same, if I speak for myself, then I am not able to speak so much among people, I am not able to open up so quickly, so one thing that is in my sister and not in me, a second thing.",
        "However, if I do the same thing, if I talk about myself, then I am not able to talk so much among people, I am not able to open up so quickly, so that is a thing present in my sister and absent in me, another thing."
      ]
    }
  ],
  "hi_words": [
    {"w": "पर", "start": 0.0, "end": 0.10},
    {"w": "अगर", "start": 0.16, "end": 0.32},
    {"w": "मैं", "start": 0.40, "end": 0.50}
  ],
  "translation_method": "nmt+llm"
}
```

---

## 4. Setup & Installation

We recommend using [uv](https://github.com/astral-sh/uv) for deterministic Python 3.12 virtual environment management:

```bash
# Clone the repository
git clone <repository-url> Bill-Cipher
cd Bill-Cipher

# Install environment and dependencies
uv sync
```

### System Requirements
- **OS:** Windows 10/11, Ubuntu 22.04+, or macOS.
- **Python:** `3.12`.
- **FFmpeg:** Required for demuxing video/audio containers (`.mp4`, `.m4a`, `.mpeg`, `.mkv`).
- **GPU:** NVIDIA GPU with CUDA support (fits in $\le 5.1\text{ GB}$ VRAM via `--staged` mode, safe for 8GB GPUs like RTX 5060 / 4060 / 3060).

---

## 5. Usage & CLI

### Batch Audio Processing
Run the complete pipeline across any directory of raw audio or video files:

```bash
# Standard Execution: Preprocess -> ASR -> Alignment -> Cadence -> IndicTrans2
uv run bill-cipher <input_dir> <output_dir> --with-t2t
```

### Staged Mode (Fit in $\le 5.1\text{ GB}$ VRAM)
For GPUs with 8 GB VRAM, execute with `--staged`. This executes Phase 1 (ASR + Aligner), frees memory, executes Phase 2 (Cadence), frees memory, and executes Phase 3 (IndicTrans2):

```bash
uv run bill-cipher data outputs --with-t2t --staged
```

### Multi-GPU Sharding (Scaling to 200 Hours)
Distribute processing across multiple GPUs or workers with deterministic modulo indexing:

```bash
CUDA_VISIBLE_DEVICES=0 uv run bill-cipher data outputs --staged --with-t2t --num-shards 2 --shard-id 0 &
CUDA_VISIBLE_DEVICES=1 uv run bill-cipher data outputs --staged --with-t2t --num-shards 2 --shard-id 1 &
```

---

### Standalone Aligner (`audio + transcript in`)

The mid-term evaluation runs the aligner on its own: one 24 kHz mono WAV and its
transcript in, word timings out. `sarvam-align` exposes exactly that path — it
loads only the Vakyansh Wav2Vec2 CTC model and runs no ASR, no punctuation
restoration, no translation, no LLM and no network call at inference time.

```bash
# Single clip -> JSON on stdout
uv run sarvam-align --audio clip.wav --transcript "मैं कल बैंक जाऊँगा।"

# Transcript from a file, JSON to a file
uv run sarvam-align --audio clip.wav --transcript-file clip.txt --out clip.json

# Batch: {"audio": "clip.wav", "hi_text": "..."} per line
uv run sarvam-align --jsonl pairs.jsonl --out aligned.jsonl

# Same, without relying on the console-script entry point
uv run python -m src.align_cli --jsonl pairs.jsonl --out aligned.jsonl

# Reject silently degraded output instead of returning a uniform timeline
uv run sarvam-align --jsonl pairs.jsonl --out aligned.jsonl --strict
```

Output record:

```json
{"id": "clip", "audio": "clip.wav", "duration": 3.42,
 "hi_words": [{"w": "मैं", "start": 0.28, "end": 0.55}],
 "n_words": 5, "align_fallback": false}
```

- `hi_words[].w` is the bare transcript word; punctuation is stripped before
  alignment (the organisers do not want it in the timings), exactly as in the
  shipped manifest.
- `align_fallback: true` means the CTC trellis could not consume the transcript
  and a uniform timeline was returned. Check this flag before trusting a run,
  or pass `--strict` to fail the run instead.
- The model is loaded from `models/vakyansh-wav2vec2-hindi-him-4200` when
  present (see `scripts/download_models.py`), so the evaluation host needs no
  Hugging Face access beyond the pre-downloaded weights.
- `scripts/align.py` is a thin wrapper over the same entrypoint; `--audio <dir>
  --transcripts <dir|manifest.jsonl>` aligns a whole folder.

---

## 6. Manifest Export & Part A Validation

### Exporting `manifest.jsonl`
Export the final Section 5.2 dataset package (creates `dataset/manifest.jsonl` and copies/links audio to `dataset/audio/<id>.wav`):

```bash
uv run python scripts/export_manifest.py --outputs outputs --dest dataset
```

### Auditing & Validation
Run the independent compliance auditor to verify 100% compliance against §3 Part A and §5.2 rules:

```bash
uv run python scripts/validate_part_a.py
```

Expected output:
```text
Validating 100 records in dataset\manifest.jsonl against Part A (§3 & §5.2)...

--- VALIDATION SUMMARY ---
Total Records: 100
Total Duration: 0.358 hours (1288.97 seconds)
RESULT: PASS - 100% COMPLIANT WITH ALL PART A & SECTION 5.2 RULES!
```

---

## 7. Test Suite

Run the test suite (77 tests):

```bash
uv run python -m pytest
```

The suite covers schema validation, silence gating, anti-phase cancellation, RMS chunking, CTC trellis monotonicity, neural punctuation, and staged VRAM lifecycle.

---

## Synthetic data engine (`voice_generation/`)

The synthetic portion of the dataset (86.50 h, 11,230 clips) was built by the
standalone engine in `voice_generation/`, included for provenance:

- **Text**: `qwen/qwen-2.5-72b-instruct` through an OpenAI-compatible endpoint;
  prompts in `voice_generation/src/text_generation/specs/prompts.py`, with a curated
  fallback engine under `voice_generation/src/text_generation/codebook/`.
- **TTS**: OmniVoice (`k2-fsa/OmniVoice`, CC-BY-NC weights).
- **QA**: Whisper large-v3 with a key-span / CER keep rule.
- Voice bank, 350 ms silence join, and a §5.2 manifest writer.

It has its own `pyproject.toml`, `uv.lock` and `config.yaml`, and runs independently
of the main pipeline.

### YouTube transcript corpus builder (`tts_corpus_builder/`)

The `friend:youtube-transcripts` text source (2,410 clips, 18.51 h) was built with
`tts_corpus_builder/`: playlist transcripts are downloaded, cleaned of caption
boilerplate and overlapping auto-caption lines, optionally punctuated by an LLM,
packed into 10–60 s clips on a target duration distribution, and audited against the
name/brand/place gazetteers. Self-contained with its own `requirements.txt`,
`config.yaml`, `playlists/` and `gazetteers/`.

## Notebooks

`notebooks/` holds the two source notebooks behind the corpus build:

- `data-scraping-pipeline.ipynb` — fetches upstream rows, cuts clips to ≤ 60 s,
  normalises to 24 kHz mono 16-bit and writes the sharded records.
- `data-filtration-pipeline.ipynb` — quality filtering: dedup, rejection rules and the
  QC pass over transcripts, timings and audio.

They are archived for provenance and read their inputs from paths set inside the
notebook; the runtime pipeline is the Python package under `src/`.

## T2T Stage Flow

```
Cadence-punctuated Hindi -> IndicTrans2 (NMT) -> LLM-1 (fix entities / semantics)  -> en_text
                         -> SimAlign sentence aligner (Hindi-ordered alignment hint)
                         -> LLM-2 (Hindi + LLM-1 output + hint -> 3 monotonic candidates)
                         -> rank: normalised average lag (asc), then normalised tau (desc)  -> en_alt
```

- **`sentences[0].en_text`**: IndicTrans2 output corrected by LLM-1 (entities and semantic errors).
- **`sentences[0].en_alt`**: the 3 LLM-2 monotonic candidates, best first. Candidates that lose content (alignment coverage below 90% of `en_text`) are dropped.
- **`translation_method`**: `nmt+llm`; `nmt` if no LLM stage produced output (for example a missing API key).

Prompts: `src/t2t/prompt/entity_prompt.txt` (LLM-1) and `src/t2t/prompt/system_prompt.txt` (LLM-2).
LLM-1 and LLM-2 share one API key and one requests-per-minute limiter, so each clip costs two LLM calls.

## metrics.csv

`scripts/push_to_hf.py` (or `--push-hf` on a run) writes one row per clip using `src/metrics.py`: NumPy only, about 13 ms per clip, cached by record + audio + reference hash. Columns cover audio quality (level, clipping, DC, crest, silence, percentile SNR estimate, spectrum), speech timing from the aligner (rates, pauses, uniform-fallback and pinned-edge detection), Hindi text hygiene (script ratios, final punctuation, repetition), translation sanity (length ratio, untranslated or Hindi-in-English) and a `qc_flags` summary. `wer`/`cer` are filled only when a reference text exists (the synthetic HF dataset ships one) and are empty otherwise, never guessed. Heavy HAA components (Stanza, NER, Praat, openSMILE, pyannote, ECAPA, NISQA/DNSMOS) were left out as too costly for the information they add on single-speaker clips.
