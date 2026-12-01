# Vision2Code Research Modules

**English** · [简体中文](README.zh-CN.md)

This directory contains the Vision2Code SFT, Agentic RL, and 6-Benchmark Evaluation packages built on NeMo RL:

- [`vision2code_sft/`](./vision2code_sft/README.md): Full-parameter (non-LoRA) `medium`-thinking Supervised Fine-Tuning (SFT) for Qwen3.5-27B (`160k` / `256k` sequence length, MTP 1+3, BF16 fast SFT worker, compatible with both H800 GPU and PPU SDK22).
- [`vision2code_agentic_rl/`](./vision2code_agentic_rl/README.md): Unified Vision2Code Harness v1 (`vision2code_harness_v1`), standalone multi-turn agentic inference, and `160k` online RL training with Score Centering (`sc`) and DINOv2 / DINOv3 / Depth-Anything-V2 rewards.
- [`vision2code_bench/`](./vision2code_bench/README.md): Full 6-benchmark evaluation suite (`3DHarnessBench`, `CC-HARD`, `VFIG`, `AnimWeb`, `Code2Video-Compass v2v`, `DrawAI-Bench`) built on `vision2code_harness_v1`, with 256-GPU unified multi-mode (`medium` / `xhigh` / `none` @ `160k`) generation and parallel official metric scoring.

For standalone inference, see the [Harness v1 guide](vision2code_agentic_rl/configs/harness/README.md).
