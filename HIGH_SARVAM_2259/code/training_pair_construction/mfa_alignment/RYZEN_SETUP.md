# Ryzen 7 / WSL2 setup

MFA is Linux-native. On Windows use **WSL2 Ubuntu**, not native PowerShell.
The package automatically uses `$HOME/mfa_work` when `/mnt/localssd` is absent.

## 1. Install WSL2 and tools

PowerShell:

```powershell
wsl --install -d Ubuntu
```

Reboot if asked, open Ubuntu once, then run:

```bash
sudo apt update
sudo apt install -y curl unzip tmux build-essential
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"
```

Check disk space (MFA environment is about 5.5 GB, plus WAV scratch):

```bash
df -h "$HOME"
nproc
free -h
```

## 2. Copy the package and private `.env`

From Windows PowerShell:

```powershell
scp "%USERPROFILE%\Desktop\sarvam-midterm-submission\2259_Sarvam\sarvam_mfa_alignment.zip" ryzen:~/mfa_work/
scp "%USERPROFILE%\Desktop\sarvam-midterm-submission\.env" ryzen:~/mfa_work/mfa_alignment.env
```

If `ryzen` is not an SSH alias, copy the files into WSL using `/mnt/c/...`
paths directly. Do not add tokens to the package or print them.

In WSL:

```bash
mkdir -p ~/mfa_work
cd ~/mfa_work
unzip -q sarvam_mfa_alignment.zip
cd mfa_alignment
mv ~/mfa_work/mfa_alignment.env .env
chmod 600 .env
```

## 3. Install

```bash
cd ~/mfa_work/mfa_alignment
bash ./setup.sh install
source ./setup.sh activate
mfa version
ffmpeg -version | head -1
```

The package uses `$HOME/venvs/mfa-align` for Python and `$HOME/venvs/mfa`
for MFA/micromamba. It also creates `$HOME/mfa_work` and `$HOME/mfa_runs`
because `/mnt/localssd` is not present on the Ryzen machine.

## 4. Validate

```bash
sarvam-mfa run --env-file .env --validate-only
```

Expected: `Joined 40732 clips across 9 parts`.

## 5. Run

Start tmux so closing the terminal does not kill the job:

```bash
tmux new -s mfa-ryzen
sarvam-mfa run --env-file .env --parts 0 --max-clips 20 --jobs 4 --no-upload
```

Then the first full part:

```bash
sarvam-mfa run --env-file .env --parts 0 --jobs 8
```

On an 8-core Ryzen 7, use `--jobs 8`; do not use 16 logical threads. If the
machine swaps or throttles, use `--jobs 6`.

Process all remaining parts:

```bash
sarvam-mfa run --env-file .env --parts all --jobs 8
```

Or split manually:

```bash
sarvam-mfa run --env-file .env --parts 0,1,2,3 --jobs 8
sarvam-mfa run --env-file .env --parts 4,5,6,7,8 --jobs 8
```

The final `manifest.json` is written only after all nine part files are present.
Do not run the manifest step concurrently from two machines.

## Expected Ryzen timing

For an 8-core Ryzen 7 and 32 GB RAM, expect approximately:

- Part 0: 20–50 minutes
- Nine parts: 3–6 hours, depending on CPU, SSD, and retries

Run `part_0` first and use `9 × part_0_time` for a better estimate.

## Recovery

- WSL/terminal closes: reopen Ubuntu and run `tmux attach -t mfa-ryzen`.
- Machine restarts: `~/mfa_work` is local persistent storage, but partial MFA
  state may be invalid; rerun the same part. Completed Hub parts are skipped.
- Upload fails: local JSONL remains under `~/mfa_runs/mfa_alignments`; rerun the
  same `--parts` command.
