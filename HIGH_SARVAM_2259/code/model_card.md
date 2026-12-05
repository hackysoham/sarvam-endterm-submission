# Sarvam S2ST Model Card

## Model Details
- **Model Name**: sarvam-s2st-rl
- **Type**: Speech-to-Text with text generation
- **Base Checkpoint**: `dhruvsarvam/sarvam-base-checkpoint@d11f5f7adddd4e9d96666d8ca810815b232e44fd`
- **Training Data**: Sarvam Part A dataset (40,732 parallel audio-text pairs)
- **Language Direction**: Hindi-English (hi-en) and Indian languages

## Architecture
- **Encoder**: Whisper-based audio encoder
- **Decoder**: Transformer with LoRA adapters
- **LoRA Rank**: 8
- **Adapters**: Applied to all transformer layers

## Training Procedure
### SFT Stage
- Supervised fine-tuning on Part A dataset
- 3 stages: v7, v9, v10
- Each stage builds on the previous checkpoint

### RL Stage
- Proximal Policy Optimization (PPO)
- Reward model: Bulbul TTS quality evaluator
- Audio temperature: 0.6
- Top-k: 250
- Seed: 20261204

## Model Assets
- **Weights**: `team2-2-59/sarvam-s2st-rl` (weights repo to be created under team2-2-59 account)
- **Dataset**: `team2-2-59/sarvam-midterm-dataset`

## Citation
```bibtex
@misc{sarvam2026s2st,
  title={Sarvam S2ST: Multi-Indian Language Speech-to-Text System},
  author={Sarvam AI Team},
  year={2026},
  url={https://sarvam.ai}
}
```