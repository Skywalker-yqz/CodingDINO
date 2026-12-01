# Vision2Code 统一 Harness v1

[English](README.md) · **简体中文**

图像或视频可以转为 SVG、HTML、Three.js、Python 图表或 Blender 场景。独立推理复用训练阶段的追加式上下文和八个工具。启动一个 OpenAI 兼容的 **vLLM 服务**，即可通过 `scripts/infer.sh`（或 `./v2c infer`）在任意图像或视频上运行完整的 `vision2code_harness_v1` 多轮编辑-渲染-视觉比对闭环。

## 沙箱和运行环境

从仓库根目录执行。准备 Python 3.12+ 的 Linux Agent 环境，安装 OpenHands、NeMo Gym、aiohttp、Jinja2、NumPy、Pillow、Pydantic 2、PyYAML。视频任务要求 PATH 中有 FFmpeg 工具。按实际使用的任务准备 shell、浏览器、Python 图表以及 Blender 的沙箱。浏览器隔离执行需要 root 拥有的文件系统及 libseccomp。在节点上部署设备节点还需要相应权限。模型、沙箱根文件系统和输入媒体由使用者提供。

需要自定义本地路径时，复制 [vision2code_harness_v1.yaml](vision2code_harness_v1.yaml)，推理通过 `--config` 选择副本，RL 通过配置的 `harness` 字段选择。

| 字段 | 默认路径或用途 |
| --- | --- |
| `shell_base` | 离线 shell 的根目录 `./runtime/sandboxes/shell` |
| `runtime_profiles.{html,video_html,svg,video_svg,threejs,video_threejs}.base` | 浏览器渲染器根目录 `./runtime/sandboxes/web_svg_threejs` |
| `runtime_profiles.pythoncode.base`、`runtime_profiles.pythoncode.render_base` | Python 图表运行时 `./runtime/sandboxes/pythoncode` 和浏览器渲染目录 |
| `runtime_profiles.blender.config.jail` | Blender 5.0.1 沙箱 `./runtime/sandboxes/blender5` |
| `threejs_asset` | Three.js 离线文件 `./runtime/assets/three.module.js` |
| `context_tokenizer` | 与服务端模型对应的 tokenizer，默认 `./models/Qwen3.5-27B` |
| `task_profiles` | 每个图像/视频输出任务对应的运行时配置 |

`V2C_AGENT_PYTHON` 选择解释器。`V2C_AGENT_RUNTIME` 指向含 `OpenHands/` 和 `agent_venv/` 的目录。`V2C_RL_DEPENDENCIES` 指定包含 `Gym-workspace/Gym` 的外部依赖目录，默认为仓库的 `3rdparty/`。每个节点用 `NEMO_RL_UID_GID_POOL_CONFIG` 指定站点身份池配置的绝对路径。`V2C_HOST_DATASET_ROOT` 可指定实际存在的宿主机数据路径，浏览器隔离探针会检查它在沙箱内不可见，默认检查宿主机上的运行时模块文件。参见[沙箱身份池](../../../../docs/vision2code-identity-pool.zh-CN.md)。

运行 `./v2c harness python`、`doctor` 或 `test` 时，可通过 `V2C_STATE_ROOT` 指定临时文件、XDG 缓存和 uv 缓存的父目录，用 `V2C_UV_BIN` 指定 uv。启动器在启动子进程前，相对于调用命令的目录解析解释器、运行时、外部依赖及状态目录的相对路径。多节点任务请在每个节点传入一致的共享绝对路径。

独立推理处理视频时，可用 `V2C_FFMPEG`、`V2C_FFPROBE` 指定宿主机解码工具的绝对可执行文件路径，未设置时从 PATH 查找。若输入文件名含空格或非 ASCII 字符，请通过 `--sample-id` 指定以字母或数字开头、只含字母、数字、点、下划线和连字符的 ID。

## 启动 vLLM 模型推理服务

使用基础模型、SFT 导出权重（`hf_final`）或 RL 导出权重启动 vLLM：

```bash
vllm serve ./checkpoints/sft_qwen27b_medium/hf_final \
  --served-model-name Qwen3.5-27B \
  --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size 4 \
  --dtype bfloat16 \
  --max-model-len 163840 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"image": 160}' \
  --trust-remote-code
```

## 运行单样本或批量推理

独立推理默认配置关闭 thinking。默认每条轨迹最多 100 次模型调用、100 次工具调用和 6 次渲染。将下面的媒体路径替换为实际文件路径。

#### 方式 A：单张图片或单个视频推理

```bash
# 图片转 SVG（显式启用 medium thinking，默认 160k 上下文）
bash research/vision2code_agentic_rl/scripts/infer.sh \
  --input /path/to/sample_target.png \
  --task svg \
  --endpoint http://127.0.0.1:8000/v1/chat/completions \
  --model Qwen3.5-27B \
  --thinking medium \
  --output ./outputs/infer_demo_svg

# 视频转 Three.js 动画（自动根据 .mp4 识别 video 模态并抽帧）
bash research/vision2code_agentic_rl/scripts/infer.sh \
  --input /path/to/sample_motion.mp4 \
  --task threejs \
  --endpoint http://127.0.0.1:8000/v1/chat/completions \
  --model Qwen3.5-27B \
  --thinking medium \
  --output ./outputs/infer_demo_video_threejs
```

支持的 `--task` 类型：`svg`、`html`、`threejs`、`chart`（Python Matplotlib）、`blender`。

#### 方式 B：JSONL 批量并发推理

准备 `infer_samples.jsonl`（每行指定 `sample_id`、`input_path`、`task` 及可选 `task_instruction`）：

```json
{"sample_id": "case_01", "input_path": "/path/to/ui.png", "task": "html"}
{"sample_id": "case_02", "input_path": "/path/to/chair.png", "task": "blender"}
{"sample_id": "case_03", "input_path": "/path/to/anim.mp4", "task": "svg"}
```

运行批量并发推理：

```bash
bash research/vision2code_agentic_rl/scripts/infer.sh \
  --input-jsonl /path/to/infer_samples.jsonl \
  --endpoint http://127.0.0.1:8000/v1/chat/completions \
  --model Qwen3.5-27B \
  --thinking medium \
  --concurrency 8 \
  --render-concurrency 8 \
  --output ./outputs/infer_batch
```

### 推理输出产物结构

单样本直接写入输出目录，批处理写入其下的 `samples/<sample_id>/`。每个样本使用唯一 ID，已有的 `result.json` 会被复用。切换模型或采样配置时使用新目录。

每个样本的输出包括：
- `submitted/<entrypoint>`：最终提交的完整源码文件（`result.svg` / `index.html` / `figure.py` / `scene.py`）。
- `submitted/rendered.png`（视频任务为 `rendered_000.png` 等序列帧）：沙箱真实渲染出的最终视觉结果。
- `result.json`：推理摘要（调用轮数、工具统计、提交状态、输出文件路径）。
- `episode/`：完整的每轮模型请求/响应记录与沙箱状态。

参见[Agentic RL 训练](../../README.zh-CN.md)及[基准评测](../../../vision2code_bench/README.zh-CN.md)。

[复跑参数传递实验](../../../../tests/parameter_forwarding/README.zh-CN.md)
