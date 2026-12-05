# Sarvam End-Term Submission (Team 2259) - Training Configuration

## Base Checkpoint
- **Repo**: Sarvam base checkpoint (private HF repository)
- **Revision**: `d11f5f7adddd4e9d96666d8ca810815b232e44fd`
- **Type**: Hibiki-Zero base checkpoint

## Training Pipeline

### Stage 1: Supervised Fine-Tuning (SFT)
- **Package / config**: `sarvam_lora_v2` → `configs/v9_full.yaml`
- **LoRA Configuration**: r=64, scaling=2.0
- **Training Data**: Part A dataset (40,732 records; 37,515 train / 1,219 val / 1,998 test)
- **Hyperparameters**:
  - Learning rate: 3e-5 (OneCycle schedule, `pct_start=0.05`)
  - Micro-batch: 4; gradient accumulation: 4 (16 pairs per optimizer step)
  - Max steps: 2,100
  - Checkpoint every: 150 steps (all checkpoints kept for selection)
  - Precision: bf16; max context: 3,000 frames
  - Max grad norm: 1.0; weight decay: 0.1; Adam betas: (0.9, 0.95)

### Stage 2: Reinforcement Learning (RL)
- **Algorithm**: GRPO with Dr.GRPO loss normalization, PPO-style clipping, DAPO-like dynamic sampling
- **Seed**: 20261204
- **Audio Temperature**: 0.7
- **Top-k Sampling**: 250
- **Reward Model**: Bulbul TTS evaluator

### Code SHA-256
```
7617f893083df793249593fe96fdb8b18e6d5646c4830a625207806a55ae355a
```

## Reproducibility Checklist
- [ ] Base checkpoint pinned to revision d11f5f7...
- [ ] All hyperparameters documented
- [ ] Random seed 20261204 used for RL
- [ ] Data manifest §5.2 JSONL pinned to revision 485ed9e95b5ed505bbe2025e92a0b49e6c2a390d
- [ ] Training code SHA-256 verified
- [ ] Hardware: NVIDIA H100 80GB HBM3 (1 GPU, 8 CPUs, 64 GB RAM)
- [ ] Environment: CUDA 12.8, Python 3.12, PyTorch 2.9.1
