# 🎙️ TTS Corpus Builder

Convert YouTube playlist transcripts into a clean, sentence-packed text corpus ready for voice cloning pipelines.

## What It Does

1. **Download** transcripts from YouTube playlists (one playlist per domain/topic)
2. **Clean** raw caption text — strips timestamps, `[Music]` tags, overlapping auto-caption lines, channel boilerplate
3. **Restore Punctuation** — optional LLM-based pass for auto-captions that have no `।` or `.`
4. **Pack into Clips** — groups sentences into 10–60 second chunks (22–120 words) using a target duration distribution
5. **Audit Named Entities** — checks coverage against your gazetteers (places, brands, names)
6. **Export** to `final_corpus.jsonl` (and optionally LJSpeech `metadata.csv`)

## Target Duration Distribution

| Clip Length | Words (Hindi ~2.2 w/s) | Share |
|-------------|------------------------|-------|
| 10 – 20 s   | 22 – 44 words          | 25%   |
| 20 – 40 s   | 44 – 88 words          | 45%   |
| 40 – 60 s   | 88 – 120 words         | 30%   |

## Project Structure

```
tts-corpus-builder/
├── playlists/                  ← Add your playlist URL files here (one per domain)
│   ├── finance.txt
│   ├── sports.txt
│   └── ...
├── transcripts/                ← Auto-populated after download step
│   ├── finance/
│   │   └── <video_id>.txt
│   └── ...
├── gazetteers/                 ← Entity lists for coverage audit
│   ├── brands.txt
│   ├── places.txt
│   └── names.txt
├── output/                     ← Generated corpus files
│   ├── final_corpus.jsonl
│   ├── metadata.csv            (LJSpeech format)
│   └── audit_report.json
├── scripts/
│   ├── 1_download_transcripts.py
│   ├── 2_clean_and_punctuate.py
│   ├── 3_pack_clips.py
│   ├── 4_audit_entities.py
│   └── 5_export.py
├── run_pipeline.py             ← Run all steps in one command
├── config.yaml                 ← All settings live here
├── requirements.txt
└── README.md
```

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the Web Interface (Recommended)
You can run the full pipeline directly from a web UI:
```bash
python app.py
```
Open **`http://127.0.0.1:5000`** in your browser to:
- Input / paste YouTube playlist URLs per domain.
- Trigger pipeline runs with real-time logs.
- Search and inspect generated clips with Channel, Title, URL, Duration, and Named Entity keys.
- Download `sentences.jsonl` (for Mr-Meeseks), `manifest.jsonl`, or all files as a `.zip`.

---

### Alternative: CLI Usage
Create `.txt` files per domain inside `playlists/` and run:
```bash
python run_pipeline.py
```

Or run steps individually:
```bash
python scripts/1_download_transcripts.py
python scripts/2_clean_and_punctuate.py
python scripts/3_pack_clips.py
python scripts/4_audit_entities.py
python scripts/5_export.py
```

## Output Formats (Mr-Meeseks & TTS Compatible)

Step 5 exports files in multiple formats ready for voice cloning pipelines:

### 1. `output/sentences.jsonl` (Direct input to Mr-Meeseks `text_source`)
Matches `Mr-Meeseks` input expectations (`data/sentences.jsonl`), including named entity `keys`, Channel Name, Video Title, and URL:
```json
{
  "id": "finance_vid01_0001",
  "text": "भारतीय रिजर्व बैंक ने ब्याज दरों में कोई बदलाव नहीं करने का फैसला लिया है।",
  "category": "finance",
  "corpus": "finance",
  "keys": ["भारतीय रिजर्व बैंक", "ब्याज दरों"],
  "channel": "Zee Business",
  "title": "RBI Policy Update Live",
  "url": "https://www.youtube.com/watch?v=vid01",
  "video_id": "vid01",
  "word_count": 35,
  "est_duration_sec": 15.9
}
```

### 2. `output/manifest.jsonl` (Matches `Mr-Meeseks` `src/schema.py` ManifestRecord)
Full manifest conforming to the competition / PS schema:
```json
{
  "id": "finance_vid01_0001",
  "audio": "audio/finance_vid01_0001.wav",
  "duration": 15.9,
  "speaker_id": "finance_speaker",
  "source": {
    "corpus": "finance",
    "source_file": "vid01.txt",
    "start": 0.0,
    "end": 15.9,
    "synthetic": true,
    "model": "omnivoice",
    "voice": "default",
    "channel": "Zee Business",
    "video_title": "RBI Policy Update Live",
    "url": "https://www.youtube.com/watch?v=vid01"
  },
  "sentences": [
    {
      "hi_text": "भारतीय रिजर्व बैंक ने ब्याज दरों में कोई बदलाव नहीं करने का फैसला लिया है।",
      "hi_start": null,
      "hi_end": null,
      "en_text": "",
      "en_alt": []
    }
  ],
  "hi_words": [],
  "translation_method": "",
  "pipeline": {
    "channel": "Zee Business",
    "video_title": "RBI Policy Update Live",
    "url": "https://www.youtube.com/watch?v=vid01",
    "domain": "finance",
    "word_count": 35
  }
}
```

### 3. `output/final_corpus.jsonl` (General JSONL)
Standard metadata format with `channel`, `title`, and `url`.

### 4. `output/metadata.csv` (LJSpeech format)
```text
finance_vid01_0001|भारतीय रिजर्व बैंक ने...|भारतीय रिजर्व बैंक ने...
```

## Supported Domains (Default)
finance, ecommerce, travel, transport, healthcare, education, legal, culture, religion, sports, news, tech, government, food, storytelling, general

Add any domain by creating a playlist file and adding it to `gazetteers/`.

## Notes
- Calibrate `words_per_sec` in `config.yaml` after testing ~20 clips with your voice model
- Cap any single YouTube channel to ≤5% of corpus to avoid style bias
- Prefer manually uploaded captions over auto-captions when possible
