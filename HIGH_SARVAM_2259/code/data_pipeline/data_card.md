# Data card: Part A dataset (Team 2259, Inter-IIT Tech Meet 15.0)

Hindi speech with verbatim Devanagari transcripts, word-level timings and
sentence-level English translations, for the Sarvam AI problem statement
"Real-time Hindi → English Speech-to-Speech Translation" (Part A).

Every figure below was computed from the shipped `manifest.jsonl` and matches
`stats.json` in the dataset repository.

## Hosting and revision

| Item | Value |
| --- | --- |
| Repository | `team2-2-59/sarvam-midterm-dataset` (private, shared with Sarvam) |
| Revision | `485ed9e95b5ed505bbe2025e92a0b49e6c2a390d` |
| Manifest | `manifest.jsonl`, one JSON object per line, §5.2 format |
| Audio | `source_audio/`, `cloned/`, `manual/` — 40,732 WAV files, repo-relative paths |
| Recorded in | `HIGH_SARVAM_2259/dataset/hf_links.txt` (URL + revision) |

Audio is mono, 16-bit PCM at 24 kHz. `audio` is a path relative to the
repository root, and every `audio` path resolves within the repository.

## Composition

| Group | Directory | Records | Hours | Speakers |
| --- | --- | ---: | ---: | ---: |
| Public corpora | `source_audio/` | 29,190 | 109.933 | 3,247 `speaker_id`s |
| Volunteer recordings | `manual/` | 312 | 2.979 | 99 |
| Synthetic (voice-cloned) | `cloned/` | 11,230 | 86.498 | 220 reference voices |
| **Total** | | **40,732** | **199.410** | |

Real speech 112.912 h (56.62%), synthetic 86.498 h (43.38%).
1,673,770 word timings; one `sentences` entry per record.
Clip length: min 10.000 s, max 60.000 s, mean 17.62 s, median 14.28 s.

### Per-corpus breakdown

| `source.corpus` | Type | Records | Hours | Licence |
| --- | --- | ---: | ---: | --- |
| `indicvoices_r_hindi` | real | 9,971 | 39.534 | CC-BY-4.0 |
| `llm-written` | synthetic | 6,435 | 47.379 | see Synthetic audio |
| `mucs_hinglish` | real | 5,867 | 21.898 | CC-BY-4.0 |
| `rasa_hindi` | real | 4,906 | 17.855 | CC-BY-4.0 |
| `shrutilipi_hindi` | real | 3,090 | 10.653 | CC-BY-4.0 |
| `indicvoices_hindi` | real | 2,874 | 11.147 | CC-BY-4.0 |
| `friend:youtube-transcripts` | synthetic | 2,410 | 18.510 | see Synthetic audio |
| `fallback:curated-rules` | synthetic | 2,385 | 20.609 | see Synthetic audio |
| `kathbath_hindi` | real | 991 | 3.105 | CC-BY-4.0 |
| `fleurs_hindi` | real | 892 | 3.406 | CC-BY-4.0 |
| `lahaja_hindi` | real | 599 | 2.334 | MIT |
| `manual_volunteer_collection_v1` | real | 312 | 2.979 | recorded by the team |
| **Total** | | **40,732** | **199.410** | |

Upstream repositories: `ai4bharat/IndicVoices-R`, `ai4bharat/IndicVoices`,
`ai4bharat/Shrutilipi`, `ai4bharat/Rasa`, `ai4bharat/Kathbath`,
`ai4bharat/Lahaja`, `google/fleurs`, and `dianavdavidson/MUCS-Hinglish`
(MUCS 2021 Hindi–English code-switched speech). Lahaja is MIT; every other
public corpus is CC-BY-4.0. Per-corpus citation text is in `LICENSE` in the
dataset repository.

The `manual_volunteer_collection_v1` clips were recorded by the team from
consenting volunteers outside the eight-member team, as permitted by the
organisers; they are not sourced from any upstream corpus.

## Hours (PS §3)

Real audio is counted as the **union of the source-file intervals used**;
synthetic audio counts **every distinct generated file**. The exporter
(`scripts/export_manifest.py`) enforces the 200 h ceiling and fails above it.

The shipped manifest is at **199.410 h**, i.e. 0.590 h (35 min) below the cap.
No source file is used by more than one record, no interval is re-used, and no
augmented variants are included, so the union rule and the plain sum agree to
within 0.06 s.

## Provenance fields

- `source.source_file` is the **bare file name** in its corpus (for example
  `5348024557885136_chunk_3.flac`), not a full `hf://` URI.
- Every `source_file` is a pre-cut upstream chunk, so `source.start` is `0.0`
  and `source.end` equals the clip duration for all 40,732 records.
- Synthetic records carry `source.model` (`omnivoice:k2-fsa/OmniVoice`) and
  `source.voice` (the reference voice id), as §5.2 requires.

## Transcripts and translations

- Hindi follows IndicVoices Level 1 ("as spoken"): Devanagari only, English
  words written in Devanagari, numbers as spoken words, sentence-final
  punctuation. Disfluencies are kept where the aligner resolved them; the
  organisers confirmed they are optional and unscored.
- `hi_words` is monotonic and non-overlapping; median 41.1 words per record.
  The word sequence matches the tokenised `hi_text` in 40,730 of 40,732
  records.
- `translation_method`: `nmt` 22,249 · `nmt+llm` 11,216 · `indictrans2` 7,267.
  `en_text` is the IndicTrans2 draft, corrected by LLM-1 for entities, numbers,
  lakh/crore units, roles and self-corrections. LLM-2 writes up to three
  monotonic, streaming-friendly alternatives in `en_alt`.
- Amounts keep the speaker's units: of 1,057 records whose Hindi contains
  लाख/करोड़, 976 keep lakh/crore in English.

## Quality checks and filtering

- Export gates (`scripts/export_manifest.py`): audio format, ≤ 60 s, non-empty
  Hindi sentences, word timings present, a translation for every sentence,
  synthetic provenance present. Rejected records and reasons go to
  `dataset/excluded.json`.
- **TTS check** (PS §3): for synthetic clips the ASR transcript is compared
  with the text the TTS was given; clips above WER 0.3 are dropped
  (mispronunciations, skipped or repeated words).
- `metrics.csv` / `metrics_summary.json`: per-clip audio, timing, text and
  translation metrics with `qc_flags` and a grade (see `README.md`).
- The shipped manifest was re-audited record by record: 0 missing or empty
  mandatory fields, 0 duplicate ids, 0 duplicate audio paths, 0 durations above
  60 s, 0 negative or out-of-clip word times, 0 malformed `source` blocks.

## Known limitations

These are measured on the shipped revision and should be read alongside the
statistics above.

- **Sentence granularity.** Each record carries a single `sentences` entry
  spanning the clip; 22,400 records (54.99%) contain more than one sentence
  inside it, so a record with several sentences has one `en_text` for all of
  them rather than one per sentence.
- **Untranscribed edges.** 2,553 records (6.27%) leave at least 2 s of the clip
  outside the transcript (head or tail); 1,485 (3.65%) have word coverage below
  40%. The aligner drops words it cannot place rather than guessing.
- **Audio naming.** 6,955 records (17.08%) have a double extension
  (`*.flac.wav`) because the upstream audio was FLAC before conversion. The
  files are WAV; only the name retains the origin.
- **Placeholder speakers.** 5,798 records (14.24%) carry a non-identifying
  `speaker_id`: `Male`/`Female` for `rasa_hindi` and
  `fleurs_hindi:unknown` for FLEURS, which do not expose speaker ids.
- **Alternatives.** `en_alt` is empty in 11,204 records (27.51%); the field is
  optional.
- **Unit retention.** 81 of 1,057 lakh/crore records (7.7%) render the amount
  as digits or in millions instead of keeping lakh/crore; a small number of
  these are numerically wrong.
- **Script noise.** 2 of 312 `manual_volunteer_collection_v1` records contain
  non-Devanagari characters and should be checked before the final round.

## Licence and consent

- Derived annotations (transcripts, word alignments, translations, manifest)
  are released under CC-BY-4.0.
- Upstream audio is redistributed under each corpus's own licence: CC-BY-4.0
  for IndicVoices-R, IndicVoices, Shrutilipi, Rasa, Kathbath, FLEURS and
  MUCS-Hinglish; MIT for Lahaja. Attribution text is in `LICENSE` and
  `THIRD_PARTY_LICENSES.md`.
- Synthetic audio was generated with `k2-fsa/OmniVoice`, whose pre-trained
  weights are **CC-BY-NC** (non-commercial), used only to build this dataset;
  no model weights are redistributed. It must not be presented as recordings
  of the reference speakers.
- Manual volunteer recordings: written informed consent was collected on
  2026-11-07. The register is `volunteer_conset_for_manual_collection.csv`
  (all 312 rows `Yes`); the signed attestation is
  `consent/CONSENT_ATTESTATION.md` and is available to Sarvam on request.
- Reference voices: the voice set used for cloning is external to this
  repository (configured as `HF_VOICES_REPO`); its consent is documented at
  the source and is available to Sarvam on request.

## Reproducibility

`scripts/rebuild.py` rebuilds every record from the shipped manifest (the
archived transcripts, translations and word timings) plus the audio it points
at, re-validates the schema, checks the audio duration and the word bounds, and
writes the rebuilt records out. It fails closed: a missing audio file, a
duration mismatch or a record that does not round-trip is a failure. PS §3
accepts equivalent output where byte-identical output is not possible, for
example with LLM non-determinism, so the rebuild replays the archived text
rather than re-calling any model. The dataset revision is pinned in
`HIGH_SARVAM_2259/dataset/hf_links.txt`.
