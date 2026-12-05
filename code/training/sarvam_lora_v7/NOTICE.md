# Notice

The source project contains no base-model weights, tokenizer files, Mimi
weights, or WAV audio. The separate GPU transfer bundle includes a selected
2,000-pair metadata JSONL and provenance/reference files, but no waveforms.
Users must verify data permissions before staging audio or uploading these
records to a Hub repository; model assets are never downloaded implicitly.

The base checkpoint is Hibiki-Zero by Kyutai. The private checkpoint README
identifies its license as **CC BY-NC-SA 4.0**; users must review and comply with
that license, including its attribution, non-commercial, and share-alike terms.
The Sarvam work is a LoRA fine-tune of that base, not a distribution of the base
weights. Users must also comply with all applicable competition/submission
rules and any terms governing their data and checkpoint access. The GPU bundle
does not grant any new rights to redistribute the selected dataset text or
metadata.

No separate license is asserted for the code in this standalone submission.
The upstream attribution/provenance and checkpoint license do not grant rights
to redistribute assets or selected training records.
