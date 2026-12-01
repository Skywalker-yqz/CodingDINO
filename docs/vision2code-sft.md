# Vision2Code training and inference

**English** · [简体中文](vision2code-sft.zh-CN.md)

The [SFT guide](../research/vision2code_sft/README.md) covers full-parameter medium-thinking training for Qwen3.5-27B on H800 and PPU SDK22. The [Agentic RL guide](../research/vision2code_agentic_rl/README.md) covers online training with 160k context, Score Centering and visual rewards. For a single image or video, use [standalone harness inference](../research/vision2code_agentic_rl/configs/harness/README.md).

## Commands

```bash
# 1. Check the environment and active configuration
./v2c status
./v2c doctor

# 2. Prepare and launch full-parameter medium-thinking SFT
bash research/vision2code_sft/scripts/prepare_sft.sh \
  --manifest ./data/sft/vision2code_medium_160k/manifest.json \
  --model ./models/Qwen3.5-27B \
  --output ./outputs/sft_qwen27b_medium_160k
bash research/vision2code_sft/scripts/train_sft.sh --campaign ./outputs/sft_qwen27b_medium_160k

# 3. Prepare and launch online RL
./v2c rl prepare \
  --settings research/vision2code_agentic_rl/configs/rl/qwen27b_sft_medium_dino_depth_third.yaml \
  --model "$PWD/checkpoints/sft_qwen27b_medium/hf_final" \
  --campaign "$PWD/outputs/rl_sft_medium_depth" --freeze-source
./v2c rl train --campaign ./outputs/rl_sft_medium_depth

# 4. Run standalone inference
./v2c infer \
  --input ./path/to/target.png \
  --task svg \
  --endpoint http://127.0.0.1:8000/v1/chat/completions \
  --model Qwen3.5-27B \
  --thinking medium \
  --output ./outputs/infer_svg
```
