# s2st_eval: Hibiki-Zero Hindi-to-English S2ST evaluation

`run_eval.py` evaluates the first N records (default 50) from
`team2-2-59/sarvam-midterm-dataset`. It generates speech with the supplied
Hibiki-Zero-style checkpoint, then computes 14 test families and writes
per-record outputs, traces, and a consolidated report.

## Current cluster workflow

The cluster now provides one persistent shared GPU allocation. Do not use
`submit.sh`, `job.slurm`, `sbatch`, `salloc`, or `srun` to request another
job. Connect with `ssh interiit-gpu`, use tmux for long runs, and coordinate
large workloads because the H100, 8 CPUs, and 64 GB RAM are shared.

## Files

| File | Purpose |
|---|---|
| `run_eval.py` | Evaluation stages and metrics; resumable by run name |
| `run_shared_gpu.sh` | Direct launcher for the existing shared GPU allocation; checks free VRAM |
| `setup.sh`, `requirements.txt` | One-time venv/package setup on `interiit` (login node) |
| `env.sh` | Activates the venv and exposes CUDA libraries used by faster-whisper |
| `run_interactive.sh` | Compatibility alias to `run_shared_gpu.sh`; does not call Slurm |
| `submit.sh`, `job.slurm` | Legacy files; do not use on the current shared-allocation setup |

## Procedure

### 1. Setup once on the login node

```bash
ssh interiit
cd ~/s2st_eval
bash setup.sh
exit
```

The setup uses `TMPDIR=$HOME/tmp` and disables pip's package cache. Do not
run model inference on `interiit`.

### 2. Run a small pilot on the GPU node

```bash
ssh interiit-gpu
tmux new -s s2st-eval
cd ~/s2st_eval
bash run_shared_gpu.sh \
  --model-repo kyutai/hibiki-zero-3b-pytorch-bf16 \
  --run-name base-pilot \
  --n-records 10 \
  --gpu-profile large
```

If evaluating a different checkpoint, replace the model repo with its HF
repo ID or local checkpoint directory. A local checkpoint directory must
contain `config.json` and every model component referenced by it. The
launcher refuses to start if less than 40 GiB of VRAM is free. Coordinate
with the team; do not kill another user's process to make room.

The program prompts for an HF token with access to both the dataset and model,
and an LLM API key for T3/I1. Accept the IndicTrans2 license for L3. Choose
`--n-records 10` for the pilot; results and caches are stored in
`eval_runs/base-pilot/` and `/mnt/localssd/$USER/s2st_eval_cache/` respectively.

To download the 10-record subset and scorer/checkpoint assets before timing
the evaluation, run this in tmux on the GPU node:

```bash
bash run_shared_gpu.sh \
  --model-repo kyutai/hibiki-zero-3b-pytorch-bf16 \
  --run-name base-pilot \
  --n-records 10 \
  --gpu-profile large \
  --prefetch-only
```

Then run the same command without `--prefetch-only` to evaluate the pilot.
Prefetch still needs HF access and local scratch space.

### 3. Full base-checkpoint evaluation

After checking the pilot results, run the desired dataset size with a new
run name. For the first 50 records:

```bash
bash run_shared_gpu.sh \
  --model-repo kyutai/hibiki-zero-3b-pytorch-bf16 \
  --run-name base-full \
  --n-records 50 \
  --gpu-profile large
```

The script resumes completed stages for the same run name. Use a new run
name for a separate checkpoint. Do not use `--force-rerun` unless you
intentionally want to recompute completed stages.

### 4. Detach, reconnect, and retrieve results

Detach from tmux with `Ctrl-b`, then `d`. Reconnect with:

```bash
ssh interiit-gpu
tmux attach -t s2st-eval
```

Results are in `~/s2st_eval/eval_runs/<run-name>/`; copy or back them up
off-cluster before the event ends. `/mnt/localssd` is temporary and wiped
when the node restarts.

## Inputs and outputs

The default dataset is downloaded from HF; each record needs `id`, an audio
path, Hindi text, and English reference text. `hi_words` word-level timings
are optional: L3 uses Hindi ASR as a fallback, and L2 uses input VAD when
those timings are absent.

Outputs include `per_record_results.jsonl`, `consolidated_results.json`,
`traces/`, `audio_out/`, `asr/`, `vad/`, and `l3_scores/`.

## Timing estimates

There is no fixed time-per-1,000-clips estimate in the code. Runtime depends
on clip durations, measured model RTF, ASR, the shared GPU, and LLM API
latency/rate limits. Prefetch models first if desired; then time a 10-50 clip
pilot to estimate the full run. For Stage A alone,
`wall_seconds ~= total_input_audio_seconds * measured_rtf_mean`. Whole-pipeline
scaling should use the pilot's total wall time because the remaining metrics
and network calls add substantial variable work.
