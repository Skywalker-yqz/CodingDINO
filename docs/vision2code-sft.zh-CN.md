# Vision2Code 全参 Medium SFT 与 Agentic RL 使用指南

[English](vision2code-sft.md) · **简体中文**

本仓库提供 **Vision2Code** 的完整训练与推理实现，包含两个核心模块：

1. **全参数量 Medium-Thinking SFT**（[`research/vision2code_sft/`](../research/vision2code_sft/README.zh-CN.md)）：
   - Qwen3.5-27B 全参微调（禁用 LoRA），联合训练 MTP 1+3 预测头，采用 `all_native_llm_outputs_v1` 全轮真实 assistant 输出监督。
   - 同时支持 **NVIDIA H800 GPU**（BF16 Fast Worker + 节点本地视觉缓存，提供 `160k` 与 `256k` 模板）与 **PPU SDK22**（8-channel Stream Gather + Paired KV Transport）。
2. **统一 Harness v1、独立推理与在线 Agentic RL**（[`research/vision2code_agentic_rl/`](../research/vision2code_agentic_rl/README.zh-CN.md)）：
   - 唯一保留扁平化后的 `vision2code_harness_v1`（无损追加式上下文、8 原子工具统一 `render` 合约）。
   - 默认 `160k`（`163840`）上下文、默认开启 **Score Centering (`sc`)** + Canonical Token Capture Ledger。
   - 提供 4 套视觉奖励（单独 `dinov2`、单独 `dinov3`、`dinov2+dinov3` 各 1/2、以及在 `threejs`/`blender` 上融合 1/3 `depth` 的 `dino_v2_v3_depth_third`）与 **12 套预设配置**（原始权重 `medium`/`none` + RL，以及 SFT 权重后 `medium` + RL）。

## 快速命令速览

```bash
# 1. 环境与配置检查
./v2c status
./v2c doctor

# 2. 全参数量 Medium SFT 准备与启动（详见 research/vision2code_sft/README.md）
bash research/vision2code_sft/scripts/prepare_sft.sh \
  --manifest ./data/sft/vision2code_medium_160k/manifest.json \
  --model ./models/Qwen3.5-27B \
  --output ./outputs/sft_qwen27b_medium_160k
bash research/vision2code_sft/scripts/train_sft.sh --campaign ./outputs/sft_qwen27b_medium_160k

# 3. Agentic RL 准备与启动（详见 research/vision2code_agentic_rl/README.md）
./v2c rl prepare \
  --settings research/vision2code_agentic_rl/configs/rl/qwen27b_sft_medium_dino_depth_third.yaml \
  --model "$PWD/checkpoints/sft_qwen27b_medium/hf_final" \
  --campaign "$PWD/outputs/rl_sft_medium_depth" --freeze-source
./v2c rl train --campaign ./outputs/rl_sft_medium_depth

# 4. 多轮智能体独立推理（详见 research/vision2code_agentic_rl/README.md）
./v2c infer \
  --input ./path/to/target.png \
  --task svg \
  --endpoint http://127.0.0.1:8000/v1/chat/completions \
  --model Qwen3.5-27B \
  --thinking medium \
  --output ./outputs/infer_svg
```
