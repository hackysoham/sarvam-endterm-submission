# Model card: Part A data engine (Team 2259, Inter-IIT Tech Meet 15.0)

Every model and API used to build the Part A dataset, declared under PS §10
rules 1 and 2. None of them is part of the submitted Part B system: the
fine-tuned checkpoint will do the translation, and no component listed here is
shipped in the container.

Licences below were read from each model's Hugging Face card, not assumed.

## Open-weight models

| Stage | Model | Used for | Licence |
| --- | --- | --- | --- |
| ASR | `bodhan-ai/indic-transcribe-core` (Canary-CTC) | Hindi verbatim transcript | Indic Open Model License v1.0 (custom, gated; access accepted) |
| Forced alignment | `Harveenchadha/vakyansh-wav2vec2-hindi-him-4200` (wav2vec2 CTC, torchaudio `forced_align`) | Hindi word start/end times | MIT |
| Punctuation | `ai4bharat/Cadence`, falling back to `ai4bharat/Cadence-Fast` when the full model is not available locally | Sentence-final punctuation and sentence splitting | MIT |
| Machine translation | `ai4bharat/indictrans2-indic-en-1B` | Draft English translation | MIT |
| Word alignment | SimAlign with `google-bert/bert-base-multilingual-cased` | Hindi–English alignment hint and candidate ranking (text side, not audio alignment) | Apache-2.0 |
| TTS / voice cloning | `k2-fsa/OmniVoice` (zero-shot voice cloning, base model `Qwen/Qwen3-0.6B`) | Synthetic Hindi audio in the `cloned/` group | Code Apache-2.0; **pre-trained weights CC-BY-NC**; Qwen base Apache-2.0 |

`k2-fsa/OmniVoice` is the only non-permissive component. Its weights are
**CC-BY-NC**, which the organisers confirmed is acceptable for Part A
("non-commercial is fine"). It is used to generate training data only; no
model weights are redistributed, and the synthetic audio is not presented as
recordings of the reference speakers.

`bodhan-ai/indic-transcribe-core` is distributed under a custom, gated licence
rather than an OSI licence. The terms were accepted when access was requested,
and the model is used only to produce transcripts for this competition.

## Closed / paid APIs (declared per PS §10 rule 2)

| API | Model | Used for | Settings |
| --- | --- | --- | --- |
| OpenCode Go — **OpenAI-compatible** chat-completions API (`https://opencode.ai/inference/go/openai/v1`) | `deepseek-v4.1-flash` | LLM-1 entity / number correction of the NMT draft (`en_text`); LLM-2 streaming-friendly alternatives (`en_alt`) | temperature 1, max 8,192 tokens, 38 requests/min. Prompts: `src/t2t/prompt/`. Every response is cached in `outputs/llm_archive.jsonl` under a hash of the full request, so `nmt+llm` records replay exactly. |
| Anthropic Claude | Claude (text generation) | Writing the Hindi seed texts that OmniVoice spoke, for `source.corpus = llm-written` | Text only; no audio and no Sarvam data involved. |

The translation LLM is reached through OpenCode Go's **OpenAI-compatible**
`/chat/completions` endpoint using the standard OpenAI Python SDK — no
provider-specific protocol, request shape or SDK is involved.
`OPENCODE_API_KEY` supplies the key. The client identifies itself as
`bill-cipher-data-pipeline/1.0` and sends a stable `x-opencode-session` id, as
the provider asks of non-OpenCode clients.

No Sarvam API output is in the dataset at present. If any is added, it must
stay in the private repository (PS §10 rule 3).

## Alignment constraint (organisers, 7 November)

The organisers require the aligner to run on its own — audio plus transcript in,
word timings out — using only open tools or models, and will run it on their own
eval audio. The Part A aligner meets this:

- implementation: `src/aligner/vakyansh.py`, `VakyanshAligner.align(wav_path, transcript)`;
- inputs: 24 kHz mono WAV and the Hindi transcript; output: `hi_words`
  `{w, start, end}`;
- models: the Vakyansh wav2vec2 CTC weights (MIT) only — no closed API, no LLM,
  no network call in this path.

The LLM stages are downstream of alignment and never produce input to it.
`SimAlign` is used only in the translation stage to rank English candidates,
not to time Hindi audio.

## Pipeline settings that affect outputs

- Audio: 24 kHz mono PCM_16, anti-phase-safe downmix, −45 dBFS silence
  pre-filter.
- Staged mode keeps every phase under 5.1 GB VRAM.
- IndicTrans2: beam search, 5 beams, batches of 16 sentences.
- `translation_method`: `nmt+llm` when LLM-1 succeeded for every sentence of the
  record, otherwise `nmt` (raw IndicTrans2) or `indictrans2`. Shipped counts:
  `nmt` 22,249 · `nmt+llm` 11,216 · `indictrans2` 7,267.
- Synthetic voices: 220 reference voices; each `source.voice` value is the
  reference id plus a take suffix, so 392 distinct strings collapse to 220
  voices.

## Limitations of this card

- The reference voice set used for cloning is external to this repository
  (configured as `HF_VOICES_REPO`); its consent record is not shipped here
  and must be evidenced from that source.
- The exact served model behind the 11,216 `nmt+llm` records can only be
  confirmed from `outputs/llm_archive.jsonl`, which is not part of the mid-term
  code bundle.
