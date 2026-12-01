# 全参数有监督微调

[English](README.md) · **简体中文**

本目录以 Qwen3.5-27B 为基础，对多模态智能体的完整轨迹进行全参数 SFT。监督目标为模型原生输出，联合训练语言主干、视觉桥接和重复使用的 MTP 预测头（三个预测步，损失权重 0.1）。H800 GPU 和 PPU SDK22 各自使用独立的启动器与数据格式。以下命令在仓库根目录执行。

## H800 输入与环境

准备所有节点均可访问的基础模型和 tokenizer、完整轨迹、轨迹引用的媒体文件，以及 Megatron/NeMo RL 训练环境。将 `V2C_LEARNER_RUNTIME` 设为包含 `mcore_fast/bin/python` 和 `vllm_fast/` 的目录，默认是仓库下的 `runtime/learner`。可通过 `V2C_LEARNER_PYTHON` 传入解释器绝对路径，供启动器和 Ray worker 共用。
若依赖检出目录位于 `3rdparty/` 外，请用 `V2C_RL_DEPENDENCIES` 指定含 `Gym-workspace/Gym` 的共享目录。运行时需要 CUDA 兼容库时，用 `V2C_CUDA_COMPAT` 指定对应目录。H800 的准备步骤将模型、语料、运行时及输出路径转换为绝对路径，供工作目录不同的 Ray worker 使用。已有源清单中的路径也需在所有节点可访问。

编码器读取完整的导出清单及其轨迹记录。记录包括多模态消息、assistant 的思考与工具调用、含渲染反馈的工具观测，以及实际生成的 finish 调用。消息中的图片和视频帧应为 worker 可读取的本地文件。所有原生 assistant 输出，包括思考模式的 reasoning 与工具参数，都参与监督。提示词、图像和工具反馈的损失权重为零。编码器分别写出两种模式的张量和回执，随后校验完整轨迹，按长度分桶、混洗，以零权重样本补齐到 64 的整数倍并冻结顺序。

```bash
SFT="$PWD/research/vision2code_sft"
export V2C_LEARNER_RUNTIME=/path/to/learner-runtime
export V2C_MODEL_PATH=/path/to/Qwen3.5-27B
EXPORT=/path/to/export-manifest.json
ENCODED=/path/to/encoded
CORPUS=/path/to/sealed-corpus
bash "$SFT/gpu_environment.sh" "$SFT/fulltrace_encode.py" \
  --export-manifest "$EXPORT" --model "$V2C_MODEL_PATH" --output "$ENCODED"
bash "$SFT/gpu_environment.sh" "$SFT/fulltrace_corpus.py" \
  --export-manifest "$EXPORT" --encoded "$ENCODED" --output "$CORPUS"
```

产物 `think/manifest.json` 和 `no_think/manifest.json` 包含逐条张量路径、SHA256、固定训练顺序、补齐数和每个 epoch 的步数。GPU 完整轨迹使用 `complete_native_outputs_and_finish_v1`。训练期间需保留全部被引用的张量和媒体，并确保样本长度在选定的上下文内。

## H800 训练

默认配置为 163,840 tokens、TP4/PP2/CP2、BF16、全局 batch 64，学习率从 5e-6 余弦衰减至 1e-6。FastSFT worker 使用 4,096-token 的分块损失计算、FP32 Adam 状态和节点本地视觉缓存。需要 262,144 tokens 时，用 `--template` 选择 `configs/sft_qwen27b_medium_fullparam_256k_mtp3.yaml`，并设置 `--seq-len 262144`。

```bash
CAMPAIGN=/path/to/shared/new-sft-campaign
bash "$SFT/scripts/prepare_sft.sh" --manifest "$CORPUS/think/manifest.json" \
  --model "$V2C_MODEL_PATH" --output "$CAMPAIGN" --nodes 16 --seq-len 163840
```

为各节点设置相同的 `MASTER_ADDR`（主节点地址）、数字任务 ID `JOB_ID` 和 `NNODES=16`。每节点设置唯一的 `NODE_ID`、从零起的 `NODE_RANK` 和本节点 8 张卡的 `CUDA_VISIBLE_DEVICES`。各节点分别启动一次。训练完成后，driver 将更新后的 MTP 层与主干一并导出为 HF safetensors，权重路径记录在 `sft_completed.json` 中。

```bash
bash "$SFT/scripts/train_sft_h800.sh" --campaign "$CAMPAIGN"
```

## PPU SDK22 训练

准备 8 个节点，每节点 16 张 PPU、对应的 SDK22 learner/gym 运行环境和已冻结的 PPU 数据集。将 [deployment_ppu_medium_stream8.json](configs/deployment_ppu_medium_stream8.json) 复制到仓库外，填写 `data_root`、`output_root`、`student`、`model_cache_root`、`pretrained_conversion_cache`、`dataset_helper_cache_root` 和 `runtime` 的绝对路径，并根据集群配置 `uv`、`cpu_python`、`socket_ifname`。默认模板使用 `student` 作为模型和 tokenizer 的位置。stream8 配置使用 8 通道集合通信、stream 级激活聚合，以及配对同步的 CP KV 传输。

PPU 入口校验 `data/READY.json` 及 `data/{think,no_think}/manifest.json`。示例配置对应原始 13,577 条独立样本，补齐 55 条，每轮 213 步。应为所选模式填写对应的 `expected_samples` 和 `manifest_sha256`。此流程采用 `all_native_llm_outputs_v1` 监督策略。生成损失掩码覆盖层时，向 `prepare_dataset.py` 传入 `--source-root`、`--output-root` 和 `--data-volume`（允许写入的新目录的父卷）。输出与冻结数据需分开存放。

```bash
export V2C_SFT_DEPLOYMENT=/path/to/your-deployment.json
python3 -B research/vision2code_sft/verify_sources.py
# 每个 PPU 节点设置 MASTER_ADDR 和相同的数字 JOB_ID 后启动
bash research/vision2code_sft/scripts/train_sft_ppu.sh think
```

也可使用统一入口 `scripts/train_sft.sh --backend h800|ppu`，其余参数直接传给相应的启动器。训练后可用 vLLM 提供 HF 权重服务并运行多轮推理，也可用 `./v2c rl prepare --settings /path/to/rl-settings.yaml --model /path/to/exported-hf --campaign /path/to/new-campaign` 以 SFT 策略准备强化学习实验。[Agentic RL 与推理说明](../vision2code_agentic_rl/README.zh-CN.md)

PPU 数据准备必须指定 `--data-volume`，新输出目录应是该目录的子目录。PPU 启动脚本使用部署配置中的 `cpu_python` 读取配置，再选择 `runtime/learner/bin/python` 启动 learner。

[CPU 传参测试](../../tests/parameter_forwarding/test_sft_paths.py)使用临时的模型、数据和运行时路径检验两类启动入口，并在 Ray 启动前读取 worker 注册参数。可在仓库根目录执行 `python -B tests/parameter_forwarding/test_sft_paths.py`。
