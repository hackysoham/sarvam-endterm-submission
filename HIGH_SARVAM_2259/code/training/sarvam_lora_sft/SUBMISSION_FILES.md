# Submission files

- `pyproject.toml`, `uv.lock` — installable project metadata and resolved lock;
  pytest is included in the `dev` dependency group.
- `setup.sh` — login-node environment install and sourceable GPU-node activation.
- `src/sarvam_lora_sft/` — standalone package and CLI.
- `src/sarvam_lora_sft/pair_selection.py` and `pair_selection_cli.py` — pinned
  ID join, alignment quality filtering, seeded selection, and provenance
  summary generation.
- `src/sarvam_lora_sft/stage_audio.py` — resumable selected-WAV staging with
  hidden, in-memory dataset-token prompts and a sanitized report.
- `src/sarvam_lora_sft/hub_upload.py` — private-repo, no-overwrite allowlist
  for the adapter and explicitly requested training artifacts.
- `configs/sarvam_lora_r32.yaml` — editable rank-32 sample configuration.
- `.env.example` — placeholders for local paths and optional Hub credentials.
- `tests/` — adapted CPU/unit tests.
- `README.md`, `NOTICE.md`, `.gitignore` — setup, provenance/licensing, and hygiene.
- `GPU_QUICKSTART.md` — transfer bundle contents and ordered login/GPU-node steps.
- The GPU transfer ZIP additionally contains the selected pair manifest,
  selected-ID Part-A reference index, and selection summary under
  `runs/data_preparation/`.
