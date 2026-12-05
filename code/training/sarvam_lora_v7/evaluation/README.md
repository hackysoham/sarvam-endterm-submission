# s2st_eval: evaluation job for the Hindi→English S2ST checkpoint

Script version of `s2st_evaluation_pipeline_3.ipynb`, with the same 14 tests, traces and consolidated report. It evaluates the first N records (default 50) of `team2-2-59/sarvam-midterm-dataset` and downloads only those records' wavs.

## Files

| File | What it does |
|---|---|
| `run_eval.py` | the pipeline (all stages, resumable) |
| `requirements.txt`, `setup.sh` | one-time virtualenv setup (login node, needs internet) |
| `env.sh` | activates the venv, sets the cuDNN path for faster-whisper |
| `job.slurm` | the SLURM batch job |
| `submit.sh` | asks for the secrets, then `sbatch job.slurm` |
| `run_interactive.sh` | `srun --pty` in the foreground; run it inside tmux |

## Steps

```bash
# 0) on your laptop
scp s2st_eval.zip user@cluster:~/
# 1) on the cluster login node
unzip s2st_eval.zip && cd s2st_eval
bash setup.sh                                   # ~10 min, once
# 2) optional, recommended if compute nodes have no or slow internet: download everything first
source env.sh
python run_eval.py --prefetch-only --model-repo <org>/<checkpoint-repo> --gpu-profile large   # 'small' for <40 GB GPUs
# 3a) interactive, inside tmux
tmux new -s eval
./run_interactive.sh --model-repo <org>/<checkpoint-repo> --run-name baseline [--offline]
#     (type the HF token and LLM key when asked; detach with Ctrl-b d, reattach: tmux attach -t eval)
# 3b) or batch
./submit.sh --model-repo <org>/<checkpoint-repo> --run-name baseline [--offline]
tail -f logs/s2st_eval_<jobid>.out
# 4) back on your laptop
scp user@cluster:~/s2st_eval/eval_runs/baseline_results.tar.gz .
```

`--model-repo` takes an HF repo id, or a local folder containing `config.json` plus the weights it names (moshi / Hibiki-Zero layout). The input-EOS marker after the last Hindi frame is on by default; pass `--no-input-eos` if the checkpoint was not trained with it.

## Outputs (`eval_runs/<run-name>/`, also packed as `eval_runs/<run-name>_results.tar.gz`)

`per_record_results.jsonl`, `consolidated_results.json`, `traces/<stage>.jsonl`, `traces/consolidation.json`, `audio_out/<id>.wav` (what a listener hears), `asr/`, `vad/`, `l3_scores/`. The job log (`logs/`) also prints the consolidated table.

## Notes

- The HF token must have read access to the dataset repo and the model repo, and its account must have accepted the licence of `ai4bharat/indictrans2-indic-en-1B` (L3).
- T3 and I1 call the LLM API, so the GPU node needs outbound internet even with `--offline`.
- Re-running with the same `--run-name` resumes; `--force-rerun` recomputes everything.
- GPU profile `auto`: ≥ 40 GB with bf16 → MetricX-24-XL in bf16 (the spec's model); smaller GPUs → MetricX-24-Large in fp32 (the Kaggle T4 setting). Scores from the two profiles are not comparable, so keep one profile for before/after comparisons.
