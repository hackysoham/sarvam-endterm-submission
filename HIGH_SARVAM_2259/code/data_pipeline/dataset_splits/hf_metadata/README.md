---
license: other
task_categories:
- audio-to-audio
language:
- hi
- en
tags:
- speech-to-speech
- translation
- hindi
- streaming
---

# Sarvam Hindi→English S2ST — bundled pairs, 92/3/5 splits

**40,732 pairs, self-contained**: Hindi audio and English audio live in this repository, so no
external download is needed to reproduce a training or evaluation run.

| split | clips | hours | en_text | en_alt |
|---|---:|---:|---:|---:|
| `splits/train/` | 37,515 | 183.46 | 26,961 | 10,554 |
| `splits/val/` | 1,219 | 5.98 | 857 | 362 |
| `splits/test/` | 1,998 | 9.97 | 1,465 | 533 |

Views: `views/test_real.jsonl` (real only), `views/test_synthetic.jsonl`,
`views/val_real.jsonl`, `views/val_synthetic.jsonl` — filtered views, never duplicated audio.
Challenge slices in `challenges/` are test-only.

## One English variant per record

`english.variant` is `en_text` or `en_alt` (11,449 records use `en_alt`), and
`english.alt_index` names the chosen alternative. The shipped audio, the text and the word/phone
alignment always belong to the *same* variant — nothing pairs an `en_alt` text with `en_text` audio.

Word and phone times come from MFA 3.4.5 on a normalised rendering of the text (numbers spelled
out), so `words` reproduce `normalized_text`, not the punctuated `text`.

English targets: Bulbul `bulbul:v3`, voice `shubh`, `en-IN`, 24 kHz, pace 1.0, temperature 0.7.
