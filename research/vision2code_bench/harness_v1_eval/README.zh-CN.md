# 使用 Vision2Code Harness v1 进行分布式评测

[English](README.md) · **简体中文**

此入口使用已冻结的六个评测集，在一个或多个思考档位下评测。每个节点使用 8 张 Hopper GPU（CUDA 计算能力 9.x）启动两个 TP4 vLLM 实例，actor 调用训练和单样本推理共用的 Harness v1。默认的 32 节点配置共启动 64 个实例。[评测指南](../README.zh-CN.md) · [Harness 源码](../../vision2code_agentic_rl/src/vision2code_agentic_rl/harness/vision2code_harness_v1/)

## 路径与输入

以下命令在仓库根目录执行。所有节点需要通过相同路径访问共享存储。请准备外部数据、模型权重、运行环境和沙箱资源。每个执行生成或评分的节点都应设置 `NEMO_RL_UID_GID_POOL_CONFIG`，指向该节点使用的沙箱身份池配置。[沙箱身份池](../../../docs/vision2code-identity-pool.zh-CN.md)

| 参数 | 输入 |
| --- | --- |
| `--cohort` | 包含 1,723 行的冻结 JSON 数组。保留原始 ID、任务提示词、资源哈希和可用标记，将 `input_path` 和可选的 `allowed_assets[*].path` 指向自己的文件。评测期间 worker 会读取这些原始路径。 |
| `--model-weights` | 共享存储上的 HF 导出模型目录和对应的 tokenizer。 |
| `--paths` | 复制 [paths.example.json](paths.example.json)，填写下述绝对路径。 |
| `--official-config` | 复制 [local.example.json](../configs/local.example.json)，填写官方仓库、数据、权重缓存、解释器和工具路径。其中的相对路径相对于评测源码目录。 |
| `--gdn-export-root` | 若模型有单独的 GDN 增量，传入含 `export_completed.json`、`native_gdn_norm_delta.safetensors`、`gdn_worker_checks/rank_000.json` 的目录，并用 `--checkpoint-step` 指定对应步数（默认 60）。普通完整 HF 模型可省略此目录。 |
| `--runtime-reuse`、`--cc-asset-cache` | 可选。前者指定复制进实验目录的运行时复用 JSON，后者指定供官方评分使用的 CC-HARD 资源清单。 |
| `--output` | 尚未创建的实验目录。准备阶段冻结源码，按档位写入配置，并将可用输入链接或复制到 `inputs/`。 |

在 `paths.example.json` 中填写对应的 `context_tokenizer`。`shell_base`、`render_base`、`blender_jail`、`pythoncode_base`、`threejs_asset` 分别对应分析 shell、网页/SVG 渲染环境、Blender 5.0.1 沙箱、Python 渲染环境和 Three.js 模块。各环境的目录结构应符合相应 profile。

`ffmpeg_bin` 填写 FFmpeg 所在的**目录**。`dino_model` 和 `dinov3_model` 填写本地评分权重。`scoring_python` 用于节点管理进程和原生 DINO 评分。actor 使用 `agent_runtime/agent_venv/bin/python`、`agent_runtime` 下的 OpenHands，以及 `cairo_root` 下的字体和动态库。推理服务使用 `vllm_python` 和 `vllm_learner_packages`。`scoring_library_paths` 和 `vllm_library_paths` 为动态库目录的 JSON 数组。各节点可从 PATH 查找 uv，或通过 `V2C_UV_BIN` 指定其绝对路径。

每条记录包含 `benchmark`、`sample_id`、`original_id`、`modality`、`output`、字符串 `input_path`、布尔值 `input_available` 和 `input_sha256`（有输入时为文件字节的 SHA256，缺失时为 JSON `null`）。可用行携带已解析的 `user_prompt`，还可包含 `task_instruction` 与获准使用的资源。若视频指令以只读形式投放，保存的提示词须以 harness 预期的原始指令后缀结尾。`code2video_compass_v2v` 的官方输入存在缺失，693 条中实际评测 **525 条**。其余 168 条保留为 `input_available: false`，写入 `missing_input` 记录并跳过模型调用。六个评测集合计每档位有 1,555 条有效输入。

如果 Gym、Megatron-Bridge 和 Automodel 位于 `3rdparty/` 之外，在准备评测前把 `V2C_RL_DEPENDENCIES` 设置为共享工作区父目录。冻结源码中的依赖链接指向该目录下的各个工作区。生成使用 `ffmpeg_bin/ffmpeg` 和 `ffmpeg_bin/ffprobe`。官方评分使用配置的 `ffmpeg` 可执行文件及同目录的 `ffprobe`。其他工具保持原有的 PATH 查找顺序。

## 生成、评分与汇总

将示例路径替换为实际位置。准备步骤只需执行一次。

```bash
EVAL=research/vision2code_bench/harness_v1_eval
CAMPAIGN=/path/to/shared/new-campaign
python3 "$EVAL/prepare_campaign.py" \
  --output "$CAMPAIGN" --cohort /path/to/cohort.json \
  --model-weights /path/to/exported/weights \
  --paths /path/to/paths.json --official-config /path/to/local.json \
  --modes medium xhigh --nodes 32 --gpus-per-node 8
```

在每个节点设置唯一的零基序号 `SOFY_NODE_RANK`、节点总数 `SOFY_NUM_NODES`、数字任务 ID `SOFY_TASK_ID` 和含 8 张卡的 `CUDA_VISIBLE_DEVICES`。也可以由调度器注入。每阶段在每个节点启动一个管理进程，等所有节点完成生成后再评分，评分完成后统一汇总一次。

```bash
RUN="$CAMPAIGN/source/RL/research/vision2code_bench/harness_v1_eval"
bash "$RUN/run_256gpu_node.sh" generate "$CAMPAIGN"
# 所有节点完成生成后
bash "$RUN/run_256gpu_node.sh" score "$CAMPAIGN"
# 所有节点评分完成后，执行一次
python3 "$RUN/collect_campaign.py" --campaign "$CAMPAIGN"
```

`--modes` 支持 `none`、`medium` 和 `xhigh`。默认每条轨迹的上下文为 163,840 tokens，最多 100 次模型调用、100 次工具调用和 6 次渲染。medium、xhigh 默认每轮分别分配 4,096、8,192 个思考 tokens。队列跨档位调度可用任务。汇总输出为 `campaign_summary.json`、各档位的 `native_final_summary.json` 和 `reports/`。

## 验证路径传递

在仓库根目录使用 Python 3.12+ 和 Pydantic 2 执行 `python -B tests/parameter_forwarding/test_eval_paths.py -v`。测试在名称含空格的临时路径中准备 1,723 条合成记录，覆盖两种权重加载方式，记录各子进程收到的参数，并汇总输入覆盖情况。

