# Sarvam Part A Data Card

## Dataset Description
- **Dataset Name**: Sarvam Part A
- **Total Records**: 40,732 parallel Hindi-to-English audio-text pairs
- **Language**: Hindi (hi) to English (en)
- **Domain**: General domain; read and conversational speech (real) plus synthetic voice-cloned speech
- **Manifest**: `manifest.jsonl` (JSONL, one record per line), §5.2 format

## Audio Specifications
- **Format**: 16-bit PCM WAV
- **Sample Rate**: 24 kHz
- **Channels**: Mono
- **Clip Duration**: ≤ 60 seconds per clip (max observed 60.0 s; 0 clips over 60 s)
- **Total Audio Duration**: 199.41 h (within the 200 h Part A cap)
  - Real speech: 112.91 h (56.6%)
  - Synthetic (voice-cloned) speech: 86.50 h (43.4%)

## Dataset Splits
| Split | Records | Hours |
|-------|---------|-------|
| Training | 37,515 | 183.46 |
| Validation | 1,219 | 5.98 |
| Test (held out) | 1,998 | 9.97 |
| **Total** | **40,732** | **199.41** |

Split ratios are approximately 92 / 3 / 5 (train / val / test). Records are grouped by speaker identity and source recording so that no group crosses splits (anti-leakage).

## Manifest Information
- **Format**: JSONL (JSON Lines)
- **Section**: §5.2 of portal guidelines
- **Record ID**: Stable unique identifier per record (`id`)
- **Top-level fields**: `id`, `audio`, `duration`, `speaker_id`, `source`, `sentences`, `hi_words`, `translation_method`
- **`source` fields**: `corpus`, `source_file`, `start`, `end`, `synthetic` (plus `model`, `voice` for synthetic audio)
- **`sentences[]` fields**: `hi_text`, `hi_start`, `hi_end`, `en_text`, `en_alt`
- **`hi_words[]` fields**: `w`, `start`, `end` (monotonic and contained within the clip)
- **No empty source fields** permitted
- `audio` paths are relative to the dataset root, e.g. `source_audio/public/<corpus>/<file>.wav`

## Dataset Statistics
- **Sentences**: 40,732 (one per record)
- **Word-level timings**: 1,673,771 (`hi_words` entries)
- **Real vs synthetic**: 29,502 real records / 11,230 synthetic records (by clip)
- **Distinct `speaker_id` values**: 3,440 (includes generic `Male`/`Female` and `fleurs_hindi:unknown` where upstream exposes none)
- **Translation methods**: `nmt` 22,249 · `indictrans2` 7,267 · `nmt+llm` 11,216
- **Alternate English translations (`en_alt`)**: present for 29,451 records

### Sources by corpus
| Corpus | Records | Hours |
|--------|---------|-------|
| indicvoices_r_hindi | 9,971 | 39.53 |
| llm-written | 6,435 | 47.38 |
| mucs_hinglish | 5,867 | 21.90 |
| rasa_hindi | 4,906 | 17.85 |
| shrutilipi_hindi | 3,090 | 10.65 |
| indicvoices_hindi | 2,874 | 11.15 |
| friend:youtube-transcripts | 2,410 | 18.51 |
| fallback:curated-rules | 2,385 | 20.61 |
| kathbath_hindi | 991 | 3.11 |
| fleurs_hindi | 892 | 3.41 |
| lahaja_hindi | 599 | 2.33 |
| manual_volunteer_collection_v1 | 312 | 2.98 |

## Creation Pipeline
1. Audio collection / recording and validation
2. Hindi transcription with forced alignment (`hi_words` timings)
3. English translation (NMT / IndicTrans2 / NMT+LLM)
4. Quality filtering
5. Manifest generation (§5.2 JSONL)
6. Group-aware splitting into train / val / test
7. Synthetic English targets generated with Bulbul TTS (`bulbul:v3`, voice `shubh`, `en-IN`, 24 kHz)

## Licence and consent

### Derived annotations
- Hindi verbatim transcripts, Hindi word alignments, English translations, `en_alt`, and the §5.2 manifest: **CC-BY-4.0**.
- Dataset metadata: **CC-0**.

### Upstream audio
Each source corpus is redistributed under its own licence:
- `indicvoices_r_hindi`, `indicvoices_hindi`, `shrutilipi_hindi`, `rasa_hindi`, `kathbath_hindi`, `fleurs_hindi`, `mucs_hinglish`: **CC-BY-4.0**.
- `lahaja_hindi`: **MIT**.
- `manual_volunteer_collection_v1`: recorded by Team 2259 from consenting volunteers; see the consent attestation below.

Attribution text is in `LICENSE` and `THIRD_PARTY_LICENSES.md`.

### Synthetic audio and text
- `llm-written`, `friend:youtube-transcripts`, and `fallback:curated-rules` are synthetic Hindi text sources; their provenance is listed in `THIRD_PARTY_LICENSES.md`.
- Synthetic Hindi audio in the `cloned/` group was generated with `k2-fsa/OmniVoice`, whose pre-trained weights are **CC-BY-NC** (non-commercial). The weights are not redistributed; the audio is used only to build this competition dataset and is not presented as recordings of the reference speakers.
- The reference voice set used for cloning is external to this repository (`HF_VOICES_REPO`); its consent is documented at the source and is available to Sarvam on request.

### Consent for volunteer recordings
- The 312 `manual_volunteer_collection_v1` recordings were made by Team 2259 from consenting volunteers outside the eight-member team.
- Informed consent was collected using a **written consent form** on **2026-11-07**. The consent register is `volunteer_conset_for_manual_collection.csv`; all 312 rows record `Yes`.
- The signed forms and the consent attestation are held by the team and are available to Sarvam on request. See `consent/CONSENT_ATTESTATION.md`. They are not included in the submission archive in order to protect participant privacy.
- The dataset is shared privately with Sarvam for this competition only; it is not for public redistribution. Sarvam API outputs, if any, must not be published (PS §10.3).

## Known limitations

- 11,281 records have no `en_alt` alternative translation (29,451 do).
- 5,798 records use non-identifying placeholder speaker IDs (`Male`, `Female`, `fleurs_hindi:unknown`); those corpora are grouped by source recording.
- 2 of the 312 manual-volunteer records contain non-Devanagari characters and should be checked before the final round.
- The reference-voice consent for synthetic audio is external and must be evidenced from the source.
- The 200 h cap applies to the train split (183.46 h); the full dataset is 199.41 h.
