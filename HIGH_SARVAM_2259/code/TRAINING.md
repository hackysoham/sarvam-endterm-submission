# Sarvam End-Term Submission (Team 2259) - Training Configuration

## Base Checkpoint
- **Repo**: `dhruvsarvam/sarvam-base-checkpoint`
- **Revision**: `d11f5f7adddd4e9d96666d8ca810815b232e44fd`
- **Type**: Base TTS model checkpoint

## Training Pipeline

### Stage 1: Supervised Fine-Tuning (SFT)
- **Versions**: v7 → v9 → v10
- **LoRA Configuration**: r=8, alpha=32, dropout=0.05
- **Training Data**: Part A dataset (40,732 records)
- **Hyperparameters**:
  - Learning rate: 1e-4 (v7), 5e-5 (v9), 3e-5 (v10)
  - Batch size: 4
  - Max steps: 4000 (v7), 3000 (v9), 2500 (v10)
  - Warmup steps: 100
  - Gradient accumulation: 8

### Stage 2: Reinforcement Learning (RL)
- **Algorithm**: PPO (Proximal Policy Optimization)
- **Seed**: 20261204
- **Audio Temperature**: 0.6
- **Top-k Sampling**: 250
- **Reward Model**: Bulbul TTS evaluator

### Code SHA-256
```
7617f893083df793249593fe96fdb8b18e6d5646c4830a625207806a55ae355a
```

## Reproducibility Checklist
- [ ] Base checkpoint pinned to revision d11f5f7…
- [ ] All hyperparameters documented
- [ ] Random seed 20261204 used for RL
- [ ] Data manifest §5.2 JSONL pinned to revision d2d8f9ed…
- [ ] Training code SHA-256 verified
- [ ] Hardware: A100 x 8, 80GB RAM
- [ ] Environment: CUDA 12.1, Python 3.11, PyTorch 2.3
```