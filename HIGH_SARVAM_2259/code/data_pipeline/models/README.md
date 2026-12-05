# Model weights

Filled by `uv run python scripts/download_models.py`, which downloads every model at a pinned
commit (see the `MODELS` list in that script):

- `indic-transcribe-core/` - ASR (gated: accept the terms on its HF page)
- `vakyansh-wav2vec2-hindi-him-4200/` - forced aligner
- `Cadence-Fast/` - punctuation
- `indictrans2-indic-en-1B/` - NMT (gated: accept the terms on its HF page)

Weights are not committed. SimAlign downloads `bert-base-multilingual-cased` itself on first use.
