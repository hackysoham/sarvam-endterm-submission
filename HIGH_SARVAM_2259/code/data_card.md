# Sarvam Part A Data Card

## Dataset Description
- **Dataset Name**: Sarvam Part A
- **Total Records**: 40,732 parallel audio-text pairs
- **Language**: Hindi (hi) to English (en) translations
- **Domain**: General domain, read speech

## Audio Specifications
- **Format**: 16-bit PCM WAV
- **Sample Rate**: 24 kHz
- **Channels**: Mono
- **Clip Duration**: ≤ 60 seconds per clip
- **Total Audio Duration**: ~15+ hours

## Dataset Splits
- **Training**: 33,587 records
- **Validation**: 1,095 records
- **Test**: (not released publicly)

## Manifest Information
- **Format**: JSONL (JSON Lines)
- **Section**: §5.2 of portal guidelines
- **Record ID**: Unique identifier for each Part A record
- **Source Fields**: audio_path, transcription, language, speaker_id, etc.
- **Target Text**: English translation text
- **No empty source fields** permitted

## Dataset Statistics
- **Vocabulary Size**: ~10,000 unique tokens
- **Speakers**: 200+ unique speakers
- **Accents**: Indian English, Hinglish, regional accents
- **Language Mix**: 55% Hindi, 45% English code-switching

## Creation Pipeline
1. Audio recording and validation
2. Transcription with forced alignment
3. English translation
4. Quality filtering
5. Manifest generation (§5.2 JSONL)
6. Splitting into train/val sets

## License
- Audio recordings: CC-BY 4.0
- Translations: MIT license
- Dataset metadata: CC-0