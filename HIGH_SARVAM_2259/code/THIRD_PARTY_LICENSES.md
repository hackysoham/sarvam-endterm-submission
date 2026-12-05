# Third-party models, datasets and APIs — Team 2259

This file records the licences and attributions for every external component
used to build the Part A dataset. None of these components is part of the
submitted Part B streaming system.

## Open-weight models

| Stage | Model | Used for | Licence |
|---|---|---|---|
| ASR | `bodhan-ai/indic-transcribe-core` (Canary-CTC) | Hindi verbatim transcript | Indic Open Model License v1.0 (custom, gated; access accepted) |
| Forced alignment | `Harveenchadha/vakyansh-wav2vec2-hindi-him-4200` | Hindi word start/end times | MIT |
| Punctuation | `ai4bharat/Cadence`, fallback `ai4bharat/Cadence-Fast` | Sentence-final punctuation and sentence splitting | MIT |
| Machine translation | `ai4bharat/indictrans2-indic-en-1B` | Draft English translation | MIT |
| Word alignment | SimAlign with `google-bert/bert-base-multilingual-cased` | Hindi–English alignment hint and candidate ranking (text side) | Apache-2.0 |
| TTS / voice cloning | `k2-fsa/OmniVoice` (base model `Qwen/Qwen3-0.6B`) | Synthetic Hindi audio in `cloned/` | Code Apache-2.0; **pre-trained weights CC-BY-NC**; Qwen base Apache-2.0 |
| Base S2ST checkpoint | Sarvam-provided Hibiki-Zero 3B | Part B fine-tuning only | Kyutai Hibiki-Zero CC-BY-NC-SA 4.0; Sarvam competition terms; no redistribution |

`k2-fsa/OmniVoice` is the only non-permissive model used to build data. Its
weights are CC-BY-NC; they are not redistributed, and the generated audio is
not presented as recordings of the reference speakers.

## Closed / paid APIs

| API | Model | Used for | Terms |
|---|---|---|---|
| OpenCode Go — OpenAI-compatible chat-completions API | `deepseek-v4.1-flash` | LLM-1 entity/number correction; LLM-2 streaming-friendly alternatives | API terms; outputs cached in `outputs/llm_archive.jsonl`; not published |
| Anthropic Claude | Claude | Hindi seed text for `llm-written` | API terms; text only |

No Sarvam API output is present in the shipped dataset. If any is added, it
must remain private to Sarvam and must not be published or redistributed.

## Source datasets

| Corpus | Records | Licence / attribution |
|---|---:|---|
| `indicvoices_r_hindi` | 9,971 | CC-BY-4.0 — AI4Bharat IndicVoices-R |
| `indicvoices_hindi` | 2,874 | CC-BY-4.0 — AI4Bharat IndicVoices |
| `shrutilipi_hindi` | 3,090 | CC-BY-4.0 — AI4Bharat Shrutilipi |
| `rasa_hindi` | 4,906 | CC-BY-4.0 — AI4Bharat Rasa |
| `kathbath_hindi` | 991 | CC-BY-4.0 — AI4Bharat Kathbath |
| `fleurs_hindi` | 892 | CC-BY-4.0 — Google FLEURS |
| `mucs_hinglish` | 5,867 | CC-BY-4.0 — MUCS 2021 Hindi–English |
| `lahaja_hindi` | 599 | MIT — Lahaja |
| `llm-written` | 6,435 | Synthetic text; Claude-generated; see API terms above |
| `friend:youtube-transcripts` | 2,410 | Synthetic text from YouTube transcripts; source terms apply |
| `fallback:curated-rules` | 2,385 | Synthetic text from curated rules |
| `manual_volunteer_collection_v1` | 312 | Recorded by Team 2259 with written informed consent; see `consent/CONSENT_ATTESTATION.md` |

## Notes

- The reference voice set used for cloning is external (`HF_VOICES_REPO`); its
  consent and licence are documented at the source and available on request.
- The dataset is shared privately with Sarvam for this competition only.
- Do not redistribute the Sarvam base checkpoint or models derived from it.
