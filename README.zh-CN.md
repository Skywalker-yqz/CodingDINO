<h1 align="center"><img src="docs/assets/codingdino/header.png" alt="CodingDINO" width="420" /></h1>

<p align="center"><a href="README.md">English</a> | 简体中文</p>

<h3 align="center">Learning to Represent What We See as Code with Agentic Reinforcement Learning</h3>

<p align="center">
  <a href="#highlights"><img src="https://img.shields.io/badge/%F0%9F%92%BB%20Vision%20to%20Code-7050ad?style=for-the-badge" alt="💻 Vision to Code" width="146" /></a>
  <a href="#training"><img src="https://img.shields.io/badge/%F0%9F%A4%96%20Agentic%20RL-367ab5?style=for-the-badge" alt="🤖 Agentic RL" width="116" /></a>
  <a href="#demo"><img src="https://img.shields.io/badge/%F0%9F%8E%AC%20Image%20%2B%20Video-548c38?style=for-the-badge" alt="🎬 Image + Video" width="140" /></a>
  <a href="#representation"><img src="https://img.shields.io/badge/%F0%9F%A7%A9%20New%20Representation-cb8625?style=for-the-badge" alt="🧩 New Representation" width="186" /></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.40817"><img src="https://img.shields.io/badge/%F0%9F%93%98%20Paper-b53f4c?style=flat-square" alt="📘 Paper" /></a>
  <a href="https://arxiv.org/pdf/2611.40817"><img src="https://img.shields.io/badge/%F0%9F%93%84%20PDF-b53f4c?style=flat-square" alt="📄 PDF" /></a>
  <a href="https://huggingface.co/Skywalker0410/CodingDINO"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Model-cb8625?style=flat-square" alt="🤗 HF Model" /></a>
  <a href="https://huggingface.co/spaces/hugging-apps/codingdino"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Demo-cb8625?style=flat-square" alt="🤗 HF Demo" /></a>
  <a href="https://www.modelscope.ai/models/Skywalker0410/CodingDINO"><img src="https://raw.githubusercontent.com/groundingpi/GroundingPI/main/docs/assets/modelscope.svg" alt="ModelScope" /></a>
  <a href="https://skywalker-yqz.github.io/CodingDINO/"><img src="https://img.shields.io/badge/%F0%9F%8C%90%20Project%20Page-367ab5?style=flat-square" alt="🌐 Project Page" /></a>
  <a href="https://github.com/Skywalker-yqz/CodingDINO"><img src="https://img.shields.io/badge/%F0%9F%92%BB%20GitHub-30363d?style=flat-square" alt="💻 GitHub" /></a>
</p>

<p align="center">
  <a href="#vllm"><img src="https://img.shields.io/badge/vLLM-548c38?style=flat-square" alt="vLLM" /></a>
  <a href="#training"><img src="https://img.shields.io/badge/Agentic%20RL%20%C2%B7%20GRPO-367ab5?style=flat-square" alt="Agentic RL · GRPO" /></a>
</p>

<p align="center"><a href="#demo">演示视频</a> · <a href="#deployment-options">部署</a> · <a href="#quick-start">快速开始</a> · <a href="#training">训练</a> · <a href="#evaluation">评测</a> · <a href="#citation">引用</a></p>

<p align="center"><img src="docs/assets/codingdino/teaser.png" alt="二维与三维任务中的图像、视频输入及对应的程序渲染结果" width="100%" /></p>

<a id="news"></a>

## 📰 新闻

- **2026-12-01** · [CodingDINO 代码](https://github.com/Skywalker-yqz/CodingDINO)已公开。
- **2026-11-30** · [模型权重](https://huggingface.co/Skywalker0410/CodingDINO)已在 Hugging Face 上线。
- **2026-11-30** · CodingDINO 论文已发布至 [arXiv](https://arxiv.org/abs/2611.40817)（[PDF](https://arxiv.org/pdf/2611.40817)）。
- **2026-11-27** · [项目主页](https://skywalker-yqz.github.io/CodingDINO/)已上线。

<a id="contents"></a>

## 🧭 目录

- [主要贡献](#highlights) · [以代码表征视觉](#representation) · [演示视频](#demo) · [结果](#results)
- [下载](#download) · [部署方式](#deployment-options) · [环境适配](#environment) · [连接 vLLM](#vllm)
- [Harness 指南](#harness) · [快速开始](#quick-start) · [批量推理](#batch-inference) · [任务与输出](#outputs)
- [训练](#training) · [评测](#evaluation) · [开发文档](#documentation) · [引用](#citation) · [许可](#license)

<a id="highlights"></a>

## ✨ 主要贡献

- 我们提出 CodingDINO，在统一的执行与渲染环境中，通过智能体强化学习训练视觉到代码模型，覆盖二维与三维场景、图像与视频。这种自训练依靠输入观测与程序渲染结果之间的一致性，将 DINO 的无标签学习原则从特征拓展到程序。
- 我们研究代码作为大语言模型视觉表征的作用。像读取冻结的 DINO 特征一样，我们通过单次生成读出这一表征，发现闭环训练既提高了初稿质量，也减少了推理所需的渲染次数。
- CodingDINO 的表现超过了底座模型和教师模型，并可与 Opus 5.5、GPT-6 Astra 等前沿模型相比。在六项基准的 **12 项主要指标中，有 10 项排名第一**，共有 10 项进入前三。**CodingDINO-Single** 无需渲染反馈，在这 12 项指标上平均保留了多轮重建质量的 **85.4%**。

<a id="representation"></a>

## 🧩 以代码表征视觉

用可执行程序重建图像和视频，可以显式表达外观、几何和随时间的变化。大语言模型可以直接检查这种组合式表征，对其进行推理和编辑。

**CodingDINO-Single** 与 **CodingDINO** 使用相同的权重。CodingDINO-Single 根据输入一次写出程序。CodingDINO 则可以在 [Harness](#harness) 中查看渲染结果并修改程序。

<a id="demo"></a>

## 🎬 演示视频

<p align="center"><a href="docs/assets/codingdino/demo.mp4"><img src="docs/assets/codingdino/demo-cover.jpg" alt="播放 CodingDINO 演示视频" width="100%" /></a></p>

<p align="center"><a href="docs/assets/codingdino/demo.mp4">▶ 播放演示视频</a></p>

<a id="download"></a>

## 📦 下载代码与权重

准备本地代码、模型权重和匹配的分词器。Harness 支持本地底座模型或 Hugging Face 格式的导出权重。以下示例均从仓库根目录运行。

[GitHub](https://github.com/Skywalker-yqz/CodingDINO) · [Hugging Face](https://huggingface.co/Skywalker0410/CodingDINO) · [ModelScope](https://www.modelscope.ai/models/Skywalker0410/CodingDINO)

<a id="deployment-options"></a>

## 🧰 部署方式

| 用途 | 运行组件 | 入口 |
| --- | --- | --- |
| 重建一张图像或一段视频 | 仓库的推理客户端、外部 vLLM 接口和目标格式对应的渲染器 | [vLLM 部署](#vllm) · [快速开始](#quick-start) |
| 批量处理素材 | 共享模型服务，按 JSONL 读取样本，分别控制智能体和渲染并发 | [批量推理](#batch-inference) |
| 训练策略 | 在 H800 或 PPU SDK22 上做全参数 SFT，再进行多轮 Agentic RL（GRPO） | [训练](#training) |
| 评测权重 | 仓库的分布式生成与官方评分流程 | [评测](#evaluation) |

<a id="environment"></a>

## 🛠️ 环境适配

模型服务和智能体可使用独立环境。模型服务需要兼容的 vLLM GPU 环境。智能体需要 Linux、Python 3.12+、OpenHands、Gym 运行环境，以及所选任务对应的渲染器。各运行时目录需单独准备。

在每个运行智能体或训练 worker 的节点上，按[沙箱身份配置](docs/vision2code-identity-pool.zh-CN.md)设置 UID/GID 池路径，再启动任务。

复制 [Harness YAML](research/vision2code_agentic_rl/configs/harness/vision2code_harness_v1.yaml)，在副本中填写本地实际路径，推理时用 `--config` 指定该副本。智能体启动器从 `V2C_AGENT_RUNTIME` 下读取 `OpenHands/` 和 `agent_venv/`，从 `V2C_RL_DEPENDENCIES` 下读取 `Gym-workspace/Gym`。

| YAML 字段 | 填写内容 |
| --- | --- |
| `context_tokenizer` | 与服务端权重匹配的本地分词器目录 |
| `shell_base` | 已准备好的 Linux shell 沙箱目录 |
| `runtime_profiles.<profile>.base` | HTML、SVG、Three.js 使用浏览器沙箱。视频选择对应的 `video_*` 配置，默认配置下，HTML 和 Three.js 任务都会读取 `threejs_asset` 指向的本地模块。 |
| `runtime_profiles.pythoncode` / `runtime_profiles.blender.config.jail` | 图表需指定 Python 沙箱和浏览器渲染目录。Blender 需指定 5.0.1 版本的沙箱。 |

视频任务需要在 `PATH` 中提供 `ffmpeg` 和 `ffprobe`，或通过 `V2C_FFMPEG`、`V2C_FFPROBE` 指定可执行文件。[Harness 指南](research/vision2code_agentic_rl/configs/harness/README.zh-CN.md) 列出了渲染目录结构和主机环境要求。

<a id="vllm"></a>

## ⚡ 将 Harness 连接到 vLLM

独立推理客户端通过 OpenAI 兼容的 Chat Completions 接口请求模型。下面是原始 Harness 指南为 SFT 导出权重启动外部 vLLM 的命令。使用时将权重路径换成本地导出目录。`Qwen3.5-27B` 是原示例中的服务别名，客户端的 `--model` 需与之一致。 [原始 Harness 指南](research/vision2code_agentic_rl/configs/harness/README.zh-CN.md)

```bash
vllm serve ./checkpoints/sft_qwen27b_medium/hf_final \
  --served-model-name Qwen3.5-27B --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size 4 --dtype bfloat16 --max-model-len 163840 \
  --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 --limit-mm-per-prompt '{"image": 160}' --trust-remote-code
```

分布式评测使用仓库自带的启动器，根据评测环境和 worker 配置构建 `vllm.entrypoints.openai.api_server` 启动命令。 [评测服务启动器](research/vision2code_bench/harness_v1_eval/vllm_server.py)

<a id="harness"></a>

## 🛠️ 视觉编程 Harness

独立推理和在线强化学习共用同一套 harness。它按输入模态和输出格式选择提示词，并给模型一个初始文件。渲染成功后，模型可将渲染图与目标对照并修改源码，渲染失败时会得到诊断信息。当前版本成功渲染后，模型可用 `finish` 提交入口文件。对于视频，这次渲染须覆盖全部指定时间戳。

| 步骤 | 工具 |
| --- | --- |
| 查看工作目录与源码 | `list_dir`、`grep_files`、`read_file` |
| 编写代码并进行本地分析 | `apply_patch`、`shell_command` |
| 执行程序、对照目标画面 | `render`、`view_image` |
| 提交已验证的入口文件 | `finish` |

[智能体主循环](research/vision2code_agentic_rl/src/vision2code_agentic_rl/harness/vision2code_harness_v1/agent.py)通过[工具接口](research/vision2code_agentic_rl/src/vision2code_agentic_rl/harness/vision2code_harness_v1/tools.py)调用[渲染后端](research/vision2code_agentic_rl/src/vision2code_agentic_rl/harness/vision2code_harness_v1/backend.py)。每条样本默认最多调用模型 100 次、调用工具 100 次、渲染 6 次，可在自己的 [harness 配置](research/vision2code_agentic_rl/configs/harness/vision2code_harness_v1.yaml) 中调整 `max_model_calls`、`max_tool_calls` 和 `max_renders`。使用 `--instruction` 可为单条输入补充要求。要更换[任务提示词模板](research/vision2code_agentic_rl/configs/harness/task_prompts.yaml)或[系统提示词](research/vision2code_agentic_rl/configs/harness/system_prompt.j2)，分别传入 `--task-prompts` 或 `--system-prompt`。

<a id="quick-start"></a>

## 🚀 快速开始

模型服务启动后，用原始 Harness 指南中的两条命令将图像重建为可编辑 SVG，或将视频重建为 Three.js 场景。将示例中的输入路径换为自己的文件。若运行环境与默认配置不同，两次调用均用 `--config /absolute/path/to/harness.yaml` 指定自己的配置。 [推理指南](research/vision2code_agentic_rl/configs/harness/README.zh-CN.md)

```bash
./v2c infer --input /path/to/target.png --task svg \
  --config research/vision2code_agentic_rl/configs/harness/vision2code_harness_v1.yaml \
  --endpoint http://127.0.0.1:8000/v1/chat/completions --model Qwen3.5-27B \
  --thinking medium --output ./outputs/infer_svg

./v2c infer --input /path/to/motion.mp4 --task threejs \
  --endpoint http://127.0.0.1:8000/v1/chat/completions --model Qwen3.5-27B \
  --thinking medium --output ./outputs/infer_threejs
```

<a id="batch-inference"></a>

## 📦 批量推理

`./v2c infer --input-jsonl` 逐行读取样本。每条记录使用唯一的 `sample_id`，相对输入路径按启动推理时的工作目录解析。把下面的原始样例保存为 JSONL 文件，并换成自己的三个输入路径。 [原始 JSONL 示例](research/vision2code_agentic_rl/configs/harness/README.zh-CN.md)

```jsonl
{"sample_id":"case_01","input_path":"/path/to/ui.png","task":"html"}
{"sample_id":"case_02","input_path":"/path/to/chair.png","task":"blender"}
{"sample_id":"case_03","input_path":"/path/to/motion.mp4","task":"svg"}
```

```bash
./v2c infer --input-jsonl /path/to/samples.jsonl \
  --endpoint http://127.0.0.1:8000/v1/chat/completions --model Qwen3.5-27B \
  --thinking medium --concurrency 8 --render-concurrency 8 --output ./outputs/infer_batch
```

推理器用两个独立的信号量分别限制运行中的样本数（`--concurrency`）和并发执行渲染的数量（`--render-concurrency`），两者默认值均为 4。完成的推理轨迹将产物写入指定输出目录下的 `samples/<sample_id>/`。重复运行时会读取已有的 `result.json`。 [批量推理实现](research/vision2code_agentic_rl/src/vision2code_agentic_rl/inference/run_inference.py)

<a id="outputs"></a>

## 🗂️ 任务格式与输出文件

单条推理通过 `--task` 选择源码格式，批量任务使用 JSONL 中的 `task` 字段。以下五种格式均支持图像和视频，表中为随附配置使用的入口文件。

| 任务 | 提交的入口文件 |
| --- | --- |
| `svg` | `result.svg` |
| `html` | `index.html` |
| `threejs` | `index.html`，包含原生 Three.js 场景 |
| `chart`（别名 `pythoncode`） | `figure.py`，用于生成 Matplotlib 图表 |
| `blender` | `scene.py`，用于生成 Blender 场景 |

- **运行记录。** `result.json` 包含 `submitted`、`failure`、`model_calls` 和 `tool_counts`。提交成功后，还会列出 `entrypoint`、`code_files` 和 `rendered_files`。
- **重建结果。** `submitted/` 保存已提交的源码及最终渲染图。单个观测对应 `rendered.png`，多个观测则按 `rendered_000.png`、`rendered_001.png` 等名称保存。
- **推理轨迹。** 在 `episode/events.jsonl` 中按顺序查看交互过程，在 `episode/completions/` 中查看每次模型调用。

<a id="training"></a>

## 🏋️ 训练

在论文实验中，我们以 **Qwen3.8-27B** 为底座，使用经验证的 **DeepSeek-V4.1-Flash** 轨迹进行监督微调，再在同一执行环境中开展多轮智能体强化学习。每条轨迹的奖励取决于程序执行的有效性，以及渲染结果与目标观测的视觉一致性。视觉评分使用冻结的 DINO 特征，Three.js 和 Blender 任务还使用相对深度。[论文 §4.1](https://arxiv.org/pdf/2611.40817#page=7) · [奖励函数，附录 B.3](https://arxiv.org/pdf/2611.40817#page=23)

<p align="center"><img src="docs/assets/codingdino/framework.png" alt="视觉编程环境、监督微调与多轮强化学习流程" width="100%" /></p>

### 监督微调（SFT）

H800 编码器对助手生成的推理、程序修改和工具调用计算损失。轨迹必须包含参与监督的 `finish` 调用，因长度上限而截断的回合会屏蔽合成的结束标记。需要准备含可访问媒体的完整轨迹、匹配的底座模型与分词器，以及 兼容的 Megatron 训练环境。 [轨迹编码器](research/vision2code_sft/fulltrace_encode.py) · [语料整理脚本](research/vision2code_sft/fulltrace_corpus.py)

在 Linux 上从仓库根目录运行，使用所有训练节点均可访问的共享路径。请将发布版 SFT 示例中的 `/path/to/Qwen3.5-27B` 换成实际用于初始化训练的本地检查点路径。依次编码轨迹、整理语料并创建训练目录。

```bash
SFT="$PWD/research/vision2code_sft"
export V2C_LEARNER_RUNTIME=/path/to/learner-runtime
export V2C_MODEL_PATH=/path/to/Qwen3.5-27B
EXPORT=/path/to/export_manifest.json
ENCODED=/path/to/encoded
CORPUS=/path/to/sealed-corpus
bash "$SFT/gpu_environment.sh" "$SFT/fulltrace_encode.py" \
  --export-manifest "$EXPORT" --model "$V2C_MODEL_PATH" --output "$ENCODED"
bash "$SFT/gpu_environment.sh" "$SFT/fulltrace_corpus.py" \
  --export-manifest "$EXPORT" --encoded "$ENCODED" --output "$CORPUS"
```

```bash
CAMPAIGN=/path/to/shared/new-sft-campaign
bash "$SFT/scripts/prepare_sft.sh" --manifest "$CORPUS/think/manifest.json" \
  --model "$V2C_MODEL_PATH" --output "$CAMPAIGN" --nodes 16 --seq-len 163840
```

在 16 个八卡节点上分别导出相同的 `MASTER_ADDR`、`NNODES=16` 和数字 `JOB_ID`。各节点设置自己的 `NODE_ID`、从零开始的 `NODE_RANK` 以及本机八张卡的 `CUDA_VISIBLE_DEVICES`。各节点均设置好上面的路径后，分别启动一次。

```bash
bash "$SFT/scripts/train_sft_h800.sh" --campaign "$CAMPAIGN"
```

训练完成后，Hugging Face 格式的权重位于 `$CAMPAIGN/sft_model/weights`，导出记录位于 `$CAMPAIGN/sft_completed.json`。 [H800 训练与导出](research/vision2code_sft/gpu_driver.py)

SDK22 启动器要求 8 个节点各配 16 张 PPU。准备 SDK22 格式的语料，其中须包含 `data/READY.json` 和 `data/{think,no_think}/manifest.json`，并在部署配置中填写与该语料匹配的样本数和清单哈希。每个节点启动一次。 [部署模板](research/vision2code_sft/configs/deployment_ppu_medium_stream8.json) · [语料校验](research/vision2code_sft/prepare.py) · [PPU 启动器](research/vision2code_sft/launch.py)

```bash
export V2C_SFT_DEPLOYMENT=/path/to/your-deployment.json
python3 -B research/vision2code_sft/verify_sources.py
# On every PPU node, with MASTER_ADDR and a common numeric JOB_ID set
bash research/vision2code_sft/scripts/train_sft_ppu.sh think
```

### 智能体强化学习（Agentic RL）

此 Agentic RL 预设使用 SFT 导出权重初始化 SingleController GRPO 训练器，每个提示采样 8 条轨迹。轨迹失败，或缺少有效的 `finish` 提交与渲染结果时，奖励为零。有效提交按对应帧计算 DINOv2-L 与 DINOv3-L 相似度的均值。Three.js 和 Blender 任务再加入相对深度一致性，三项等权。最后对各帧得分取平均，得到整条轨迹的奖励。 [训练预设](research/vision2code_agentic_rl/configs/rl/qwen27b_sft_medium_dino_depth_third.yaml) · [GRPO 训练器](research/vision2code_agentic_rl/src/vision2code_agentic_rl/training/rl_driver.py) · [奖励计算](research/vision2code_agentic_rl/src/vision2code_agentic_rl/training/rl_reward.py)

先在共享存储上准备训练和验证 JSONL、对应清单及奖励模型权重。下例中的 `CAMPAIGN` 指上一节的 H800 SFT 任务目录，`--model` 直接读取它导出的权重。若从其他 SFT 检查点开始，填入其 Hugging Face 格式的导出目录。`--freeze-source` 会为本次 RL 训练保存源码快照。 [路径配置](research/vision2code_agentic_rl/README.zh-CN.md)

```bash
project=research/vision2code_agentic_rl
campaign="$PWD/outputs/rl_sft_medium_depth"
./v2c rl prepare \
  --settings "$project/configs/rl/qwen27b_sft_medium_dino_depth_third.yaml" \
  --model "$CAMPAIGN/sft_model/weights" \
  --campaign "$campaign" --freeze-source
```

先在每个节点完成[沙箱身份配置](docs/vision2code-identity-pool.zh-CN.md)，再分别启动训练。各节点使用相同的 `MASTER_ADDR`、`NNODES`、数字 `JOB_ID`，并分别设置从零开始的 `NODE_RANK`。恢复用检查点保存在 `checkpoints/`，验证指标保存在 `run/evaluations/`，最佳检查点的路径记录在 `best_validation_checkpoint.json`。

```bash
export MASTER_ADDR="rank0.example.org" NNODES=16 JOB_ID=1001
export NODE_RANK=0  # Set separately on each node: 0 through NNODES-1.
campaign="$PWD/outputs/rl_sft_medium_depth"
bash "$campaign/source/RL/research/vision2code_agentic_rl/scripts/train_rl.sh" \
  --campaign "$campaign"
```

准备脚本校验数据划分清单，并写出分布式启动器读取的配置。 [训练任务准备](research/vision2code_agentic_rl/src/vision2code_agentic_rl/training/rl_config.py) · [检查点选择](research/vision2code_agentic_rl/src/vision2code_agentic_rl/training/rl_retention.py)

<a id="evaluation"></a>

## 📈 评测

评测程序先导出已提交的源码，再调用各基准对应的评分器。下表列出固定评测集的记录数，各指标另行统计实际评分覆盖数。 [基准配置](research/vision2code_bench/configs/benchmarks-six.yaml) · [评分任务调度](research/vision2code_bench/harness_v1_eval/fast_official_scorer.py)

| 基准及评分脚本 | 记录数 | 输入 → 提交 | 评分方式 |
| --- | ---: | --- | --- |
| [3DHarnessBench](research/vision2code_bench/scripts/score_worker.py) | 100 | 带纹理的单视图 → Blender | 将提交场景封装后，调用官方评测器，以 Blender 运行 `Single-view` 设置。 |
| [CC-HARD](research/vision2code_bench/adapters/score_cc_hard.py) | 128 | 网页截图 → HTML | 比较 DOM 树，用同一浏览器渲染参考与提交页面，计算 CLIP 和 VisualScore。 |
| [VFIG-Bench](research/vision2code_bench/adapters/score_vfig.py) | 598 | 图表 → SVG | 用本地 VFig 指标比较目标图和渲染图，包括 SSIM 和原始 LPIPS 距离。ID、OOD 分别汇总。 |
| [DrawAI-Bench Lite](research/vision2code_bench/adapters/score_drawai.py) | 80 | 示意图 → SVG | 对提交的 SVG 运行官方 9 项规则，逐项记录有效样本数。 |
| [AnimWeb-Bench](research/vision2code_bench/adapters/score_animweb.py) | 124 | 参考动画 → HTML | 以 30 fps 重渲染提交页面，调用官方评分器评估关键帧外观和动画片段运动。 |
| [Code2Video-Compass（V2V）](research/vision2code_bench/adapters/score_compass.py) | 693 | 视频 → HTML | 在重渲染的视频上运行 Compass 的本地评分阶段，包括时序对齐、外观保真度和运动保真度。 |

准备脚本校验 1,723 条记录和 1,555 条可用输入。Code2Video-Compass 的 693 条记录中有 525 段视频可用，其余 168 条标记为 `missing_input`，不发起模型请求。请在共享存储上准备固定评测清单 JSON、媒体、指标权重和指定版本的评分器代码。各数据集与主模型日志见评测指南。 [评测指南](research/vision2code_bench/README.zh-CN.md) · [样本清单校验](research/vision2code_bench/harness_v1_eval/prepare_campaign.py) · [运行环境模板](research/vision2code_bench/harness_v1_eval/paths.example.json) · [评分器配置](research/vision2code_bench/configs/local.example.json)

下面的原始示例使用自包含的 Hugging Face 导出权重。若原生 GDN 增量单独存放，用 `--gdn-export-root` 指定实际目录，并将 `--checkpoint-step` 设为导出记录中的步数。 [分布式评测指南](research/vision2code_bench/harness_v1_eval/README.zh-CN.md)

```bash
EVAL=research/vision2code_bench/harness_v1_eval
CAMPAIGN=/path/to/shared/new-campaign
python3 "$EVAL/prepare_campaign.py" \
  --output "$CAMPAIGN" --cohort /path/to/cohort.json \
  --model-weights /path/to/exported/weights \
  --paths /path/to/paths.json --official-config /path/to/local.json \
  --modes medium xhigh --nodes 32 --gpus-per-node 8
```

在每个分配到的节点设置 `SOFY_NODE_RANK`、`SOFY_NUM_NODES`、`SOFY_TASK_ID`、`CUDA_VISIBLE_DEVICES` 和沙箱身份配置。各节点先运行生成，待所有节点完成后，再分别运行评分。部分官方评分器会执行提交的程序，需为评分进程提供隔离环境。待评分结束后统一汇总一次。

```bash
RUN="$CAMPAIGN/source/RL/research/vision2code_bench/harness_v1_eval"
bash "$RUN/run_256gpu_node.sh" generate "$CAMPAIGN"
# On all nodes after generation
bash "$RUN/run_256gpu_node.sh" score "$CAMPAIGN"
# Once after scoring
python3 "$RUN/collect_campaign.py" --campaign "$CAMPAIGN"
```

评分结束后，在各模式运行目录的 `reports/progress.json` 中查看每项基准的指标、覆盖数和评分错误。DrawAI 的 9 项规则单独汇总到 `official_drawai_rules/summary.json`。任务级汇总文件为 `campaign_summary.json`。 [报告汇总脚本](research/vision2code_bench/harness_v1_eval/collect_campaign.py)

<a id="results"></a>

## 📊 结果

雷达图对比了 CodingDINO、CodingDINO-Single 和主要基线模型在六项基准上的表现。论文对主要指标排名时，将 CodingDINO 与基线模型比较，单次生成变体和训练阶段的消融模型不计入排名。[论文图 3 和表 1](https://arxiv.org/pdf/2611.40817#page=8)

<p align="center"><img src="docs/assets/codingdino/benchmark-results.png" alt="CodingDINO、CodingDINO-Single 和主要基线在六项基准、12 项指标上的表现" width="82%" /></p>

<details>
<summary>渲染预算与重建示例</summary>

<p align="center"><img src="docs/assets/codingdino/render-budget.png" alt="渲染预算为 1、2、4、6 次时，达到教师质量的任务比例和每项任务的 token 开销" width="100%" /></p>

<p align="center"><img src="docs/assets/codingdino/threejs-reconstruction.png" alt="使用 Three.js 重建场景布局与视角" width="100%" /></p>

<p align="center"><img src="docs/assets/codingdino/editable-scenes.png" alt="抬高摄像机、加宽纸箱或仅保留马群中的一匹马，Three.js 场景在修改前后的渲染对比" width="100%" /></p>

</details>

<a id="documentation"></a>

## 📚 开发文档

| 指南 | 内容 |
| --- | --- |
| [Harness 与推理](research/vision2code_agentic_rl/configs/harness/README.zh-CN.md) | 智能体环境、渲染配置、图像与视频输入、批处理 |
| [监督微调](research/vision2code_sft/README.zh-CN.md) | 轨迹转换、监督 token 选择、H800 与 PPU SDK22 启动方式 |
| [智能体强化学习](research/vision2code_agentic_rl/README.zh-CN.md) | 训练集划分、奖励配置、训练任务与检查点 |
| [评测套件](research/vision2code_bench/README.zh-CN.md) | 六项基准数据、评分器配置、主模型日志 |
| [分布式评测](research/vision2code_bench/harness_v1_eval/README.zh-CN.md) | 路径模板、生成 worker、官方评分与报告汇总 |

<a id="citation"></a>

## 📖 引用

```bibtex
@article{yu2026codingdino,
  title={{CodingDINO}: Learning to Represent What We See as Code with Agentic Reinforcement Learning},
  author={Yu, Qize and Zhang, Hanzhen and Chen, Yue and Lu, Jiarui and Chen, Tianxing and Huang, Siqiao and Song, Wenxuan and He, Minghua and Wang, Yuran and Niu, Junbo and others},
  journal={arXiv preprint arXiv:2611.40817},
  year={2026}
}
```

<a id="license"></a>

## 📄 许可

CodingDINO 原创代码采用 [Apache 2.0](LICENSE)。随仓库分发的第三方组件保留各自版权和许可，详见[第三方声明](THIRD_PARTY_NOTICES.md)。
