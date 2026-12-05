# Sarvam MFA alignment package

Standalone replacement for `mfa_align_kaggle_sarvam.ipynb`. It joins the English
transcripts in `team2-2-59/sarvam-midterm-dataset` to the head-trimmed WAVs in
`samplergugu/sarvam-checkpoint-ft-pairs`, runs Montreal Forced Aligner with the
English ARPAbet acoustic/G2P models, and uploads one JSONL per part plus the
dictionary and a final manifest.

MFA is a **CPU** workload. The H100 is not used for alignment; the package runs
on the shared GPU node because that is where the team's compute allocation is,
but `--jobs` defaults to 4 so the shared 8 CPUs remain usable by others. While
one part is being aligned, the next part downloads in a single background
thread, so network wait overlaps CPU alignment. Parts are processed one at a
time to avoid competing MFA jobs on the shared node.

## Package contents

- `setup.sh` — installs the Python orchestrator and MFA/ffmpeg environment.
- `src/sarvam_mfa_alignment/` — data validation, normalization, MFA invocation,
  JSON parsing, and Hub upload.
- `tests/` — offline normalization, environment, and MFA JSON tests.
- `pyproject.toml` / `uv.lock` — pinned Python dependencies.
- `.env.example` — token variable names and non-secret settings.
- `RYZEN_SETUP.md` — standalone Ryzen/WSL2 instructions.
- `setup.sh activate` does not install anything; it only selects the existing
  environments and prepares scratch/output directories.

The `.env` file is intentionally **not** included in the package.

## Credentials

The package requires two different tokens:

- `HF_TOKEN1` — read access to `team2-2-59/sarvam-midterm-dataset`.
- `HF_TOKEN2` — write access to `samplergugu/sarvam-checkpoint-ft-pairs`.

The code checks the account role for `HF_TOKEN2` before starting. It never
prints token values or writes them to logs. Put them in a local `.env` and
`chmod 600` it.

## Verified data contract

The package was checked against the actual private repositories:

- Audio repo: `samplergugu/sarvam-checkpoint-ft-pairs`
- Pinned audio revision for the checked run:
  `e2ff7a9e31d178943b2d7203454b5891a106cacc`
- Text repo: `team2-2-59/sarvam-midterm-dataset`
- Pinned text revision:
  `790f4d34b0b22a5c30996c85b141548e42b55512`
- Join: 40,732 clips, 9 parts (`part_0` through `part_8`)
- Every clip has a `trim_plan.jsonl` destination and a nonempty `en_text`
- The package validates all IDs before running MFA

## Output schema

Each `mfa_alignments/part_N.jsonl` row contains:

```json
{
  "id": "clip id",
  "file_name": "english_head_trimmed/part_N/<id>.wav",
  "duration": 12.34,
  "en_text": "original transcript",
  "normalized_text": "text supplied to MFA",
  "status": "aligned",
  "words": [{"word": "hello", "start": 0.1, "end": 0.3}],
  "phones": [{"phone": "HH", "start": 0.1, "end": 0.2}],
  "num_words": 1,
  "words_match": true
}
```

`status` is one of `aligned`, `failed`, or `decode_error`. Failed rows are kept
for audit; they are not silently dropped. The final `manifest.json` is written
only when all nine part files exist and includes counts, revisions, MFA version,
dictionary path, and per-part status counts.

## What was wrong with the Kaggle notebook

The notebook was a useful prototype, but it was not safe or reliable for the
cluster:

1. **Root-only setup.** It creates a `mfauser` and runs MFA through `su` because
   Kaggle runs as root. The cluster user is already non-root; `useradd`/`su`
   would fail. This package never creates users or uses `sudo`.
2. **Kaggle-only secrets and paths.** It reads `kaggle_secrets` and writes to
   `/tmp` and `/kaggle/working`. The package reads `.env` (`HF_TOKEN1`,
   `HF_TOKEN2`), uses local-SSD scratch for downloads, and persistent `$HOME` for
   final outputs.
3. **Token parser edge case.** Quoted `.env` values with an inline comment are
   common in this project; a naive parser includes the comment and produces a
   401. `python-dotenv` is used instead.
4. **Shared-CPU use.** `NUM_JOBS = os.cpu_count()` can monopolize all 8 CPUs.
   The package defaults to 4 and never launches a Slurm job.
5. **Currency normalization bug.** The notebook converted `$5` to
   `dollars five` instead of `five dollars`; the package fixes that.
6. **Weak MFA JSON parsing.** The package tolerates MFA tier mappings/lists,
   `start`/`begin`, dict/list entries, and skips empty intervals.
7. **Dictionary/commit races.** A remote dictionary that is incomplete is
   rejected unless `--overwrite` is supplied; per-part files are skipped only
   after a fresh remote listing.
8. **Stale skip state.** The package re-lists the repo before each part instead
   of trusting one snapshot from notebook startup.
9. **Join validation.** It validates the full `trim_plan.jsonl` / WAV / text
   join before any MFA work: 40,732 clips across 9 parts, exact source revision,
   no missing or conflicting transcript IDs.

## Setup

For a standalone Ryzen/Windows machine, use [`RYZEN_SETUP.md`](RYZEN_SETUP.md).
For the shared H100 node, continue below.

### 1. Upload from Windows

```powershell
ssh interiit "mkdir -p ~/mfa_work"
scp -r "%USERPROFILE%\Desktop\sarvam-midterm-submission\2259_Sarvam\mfa_alignment" interiit:~/mfa_work/
scp "%USERPROFILE%\Desktop\sarvam-midterm-submission\.env" interiit:~/mfa_work/mfa_alignment/.env
```

The `.env` must contain:

```dotenv
HF_TOKEN1=...   # team2-2-59/sarvam-midterm-dataset read token
HF_TOKEN2=...   # samplergugu write token
```

Do not print or commit those values.

### 2. Install on the login node

```bash
ssh interiit
cd ~/mfa_work/mfa_alignment
chmod 600 .env
bash ./setup.sh install
```

This creates the Python orchestrator at `$HOME/venvs/mfa-align` and the MFA
micromamba environment at `$HOME/venvs/mfa`. MFA model files are stored under
`$HOME/.mfa` on first use.

### 3. Activate on the GPU node

```bash
ssh interiit-gpu
cd ~/mfa_work/mfa_alignment
source ./setup.sh activate
tmux new -s mfa-align
```

Expected directories:

- scratch: `/mnt/localssd/$USER/mfa_work`
- persistent output: `$HOME/mfa_runs`
- MFA data: `$HOME/.mfa`
- HF cache: `/mnt/localssd/$USER/hf`

## Run order

Inside tmux:

```bash
# 1. Validate tokens, revisions, trim-plan, 40,732 ID join, and normalization.
sarvam-mfa run --env-file .env --validate-only

# 2. Tiny end-to-end MFA smoke test (20 clips from part 0; no upload).
sarvam-mfa run --env-file .env --parts 0 --max-clips 20 --jobs 4 --no-upload

# 3. First full part.
sarvam-mfa run --env-file .env --parts 0 --jobs 4

# 4. Remaining parts, or all (already-uploaded parts are skipped).
sarvam-mfa run --env-file .env --parts all --jobs 4
```

The run writes part JSONL files under `$HOME/mfa_runs/mfa_alignments/` and
uploads them to `mfa_alignments/part_N.jsonl` in the audio repo. The dictionary
is uploaded once. `manifest.json` is written only after all nine parts exist.

For a controlled split:

```bash
sarvam-mfa run --env-file .env --parts 0,1,2 --jobs 4
sarvam-mfa run --env-file .env --parts 3,4,5 --jobs 4
sarvam-mfa run --env-file .env --parts 6,7,8 --jobs 4
```

Do not run multiple MFA processes concurrently on the shared 8-CPU node without
coordinating with the team. MFA is CPU-bound; a second process will slow the
first.

## Recovery

- SSH drop: reconnect with `ssh interiit-gpu`, then `tmux attach -t mfa-align`.
- Node restart: `/mnt/localssd/$USER` is wiped. The package re-downloads the
  selected part and rebuilds scratch data. `$HOME/mfa_runs`, `$HOME/.mfa`, and
  committed Hub parts survive.
- Failed part upload: the local JSONL remains in `$HOME/mfa_runs/mfa_alignments`;
  rerun the same `--parts` command. It will retry the upload.
- Existing complete remote part: skipped unless `--overwrite` is supplied.
- Existing incomplete remote dictionary: refused; use `--overwrite` to
  regenerate it.
- A part with decode or alignment failures is still written with explicit
  `status` values so it can be audited and retried.

## Runtime expectations

MFA is CPU-only. The H100 GPU is not used. Approximate wall time for the full
dataset (roughly 173–200 audio hours):

- 4 CPU workers: 5–12 hours
- 8 CPU workers: 2.5–6 hours
- 8-core Ryzen 7 with 32 GB RAM: 3–6 hours

These are estimates, not a benchmark on this exact corpus. Run `part_0` and use
`9 × part_0_time` for the full run. `part_8` is smaller. The first run also
includes model downloads and G2P dictionary generation.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `missing .../venvs/mfa-align` | Run `bash ./setup.sh install` on the login/host machine, then `source ./setup.sh activate`. |
| `activate` is not executable | The current setup checks for a readable file; if using an older copy, `chmod u+x "$HOME/venvs/mfa-align/bin/activate"`. |
| `/mnt/localssd` missing | Expected on a Ryzen machine. The package falls back to `$HOME/mfa_work` and `$HOME/hf`. |
| `401` from Hugging Face | Check that `.env` has the correct `HF_TOKEN1`/`HF_TOKEN2`; do not paste tokens into the shell. |
| `HF_TOKEN2 must be a write token` | Replace `HF_TOKEN2` with a write token for `samplergugu`. |
| MFA missing transcript words | inspect the `missing` list; regenerate the dictionary with `--overwrite` only after checking normalization. |
| Existing remote part is skipped | Use `--overwrite` to redo it, or leave it as completed. |
| Existing remote dictionary is incomplete | Rerun the preparation step with `--overwrite`. |
| MFA run interrupted | Reconnect to tmux and rerun the same `--parts` command; completed Hub parts are skipped. |
| No `manifest.json` | It is written only after all nine part JSONLs exist in the Hub. Run `--parts all` once from one machine after both machines finish. |

## Known limitations

- MFA is CPU-only and cannot use the H100 GPU.
- MFA output is word/phone timing, not a translation-quality metric.
- The package does not evaluate alignment accuracy against a gold corpus.
- A full run has not yet been executed in this environment; run the 20-clip
  smoke test before launching all nine parts.
- Two machines can process different parts concurrently, but only one process
  should generate the dictionary and only one process should write the final
  `manifest.json`.
