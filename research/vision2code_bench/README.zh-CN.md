# CodingDINO 六项评测

[English](README.md) | **简体中文**

本指南对应 Agentic RL 权重的 `vision2code_harness_v1` 评测流程。先准备数据、运行时与评分依赖，再按[多节点评测指南](harness_v1_eval/README.zh-CN.md)冻结 cohort，运行生成、评分与汇总。

## 权重、配置与数据

- **模型**：`--model-weights` 指向可用于 vLLM 的 Hugging Face 权重目录。RL Step-60 原生导出另需通过 `--gdn-export-root` 指定含 GDN RMSNorm 增量的导出目录。`Mix60BenchWorker` 恢复 48 层 GDN 参数并检查哈希。原始 Megatron checkpoint 用于续训或导出。详见[训练指南](../vision2code_agentic_rl/README.zh-CN.md)。
- **输入**：`--cohort` 指向含 1,723 条记录的冻结 JSON 清单。所有节点必须可访问其中的输入文件和允许使用的素材。数据索引中 `private_references` 内的参考源码与标注仅供评分使用。参见[数据目录历史](docs/data-catalog-history.zh-CN.md)。
- **运行时**：复制 `harness_v1_eval/paths.example.json`，按实际环境填写 tokenizer、沙箱、浏览器、Blender、推理环境与双 DINO 权重路径，用 `--paths` 传入。
- **官方评分**：复制 `configs/local.example.json`，填写所有节点可读的绝对路径。以下命令在本目录执行。请将 `OFFICIAL` 改为已编辑的配置文件位置。

```bash
OFFICIAL=/absolute/path/to/local.json
python scripts/bootstrap_repos.py --config "$OFFICIAL"
python scripts/doctor.py --config "$OFFICIAL"
```

评分数据根目录由 `data_root` 指定。`repos` 用于检出固定版本的官方仓库，`models` 包含离线指标权重，`dinov2_large` 与 `dinov3_large` 指定各自编码器，`runtime_root` 保存独立评分环境和缓存，`agent_runtime` 提供 agent 环境。另需配置 `ffmpeg`、`blender`、`cairo`、`cuda_compat`、`torch_libraries` 和本仓库的 `nemo_rl` 路径。启动评测时用 `--official-config "$OFFICIAL"` 传入同一文件。依赖和缓存布局见[环境说明](docs/environment.zh-CN.md)。

## 六个评测集与思考模式

### 1. 六大评测集（固定 1,723 条 Cohort）

| 评测集 | 任务类型 | 总样本数 | 可用输入 | 缺失输入 | 目标产物 |
| --- | --- | ---: | ---: | ---: | --- |
| [`3dharnessbench`](https://huggingface.co/datasets/lingada/3DHarnessBench) | `img2blender` | 100 | 100 | 0 | Blender 5.0.1 `scene.py` |
| [`cc_hard`](https://huggingface.co/datasets/xcodemind/CC-HARD) | `img2web` | 128 | 128 | 0 | HTML/CSS/JS `index.html` |
| [`vfig`（ID + OOD）](https://huggingface.co/datasets/QijiaHe/VFIG-Bench) | `img2svg` | 598 | 598 | 0 | SVG `result.svg` |
| [`animweb_bench_official`](https://huggingface.co/datasets/starry1001/AnimWeb-Bench) | `video2web` | 124 | 124 | 0 | 动态网页 `index.html` |
| [`code2video_compass_v2v`](https://huggingface.co/datasets/code2video-compass/Code2Video-Compass) | `video2code` | 693 | 525 | 168 | 动态可视化网页 `index.html` |
| [`drawai_bench`（Lite v2.0.0）](https://huggingface.co/datasets/caopu/DrawAI-Bench-Lite) | `img2svg` | 80 | 80 | 0 | 可编辑学术图表 SVG `result.svg` |
| **合计** | — | **1,723** | **1,555** | **168** | — |

> `code2video_compass_v2v` 的 168 条公开源不可下载样本保留为 `missing_input` 记录，不发起模型请求，也不计作模型失败。

### 2. `vision2code_harness_v1` 统一 160k 评测协议

- **上下文与工具预算**：`context_tokens = 163840`（`160k`，vLLM 精确服务端上下文计量 `context_budget_source = "vllm"`）、`max_output_tokens = 163840`、`max_model_calls = 100`、`max_tool_calls = 100`、`max_renders = 6`、仅显式有效 `finish` 计为提交（无超时强制自动提交）。
- **采样与推理引擎对齐**：`temperature = 0.6`、`top_p = 0.95`、MTP 3-token 投机解码、Prefix Caching 开启、固定 8K KV 分区 FA4 注意力与 `Mix60BenchWorker` 原生 GDN 权重恢复。
- **思考档位定义**：
  - **`medium` (`medium_160k`)**：`enable_thinking = true, preserve_thinking = true, reasoning_effort = "medium"`，单轮思考上限 `thinking_budget_tokens = 4096`，单轮生成上限 `max_turn_tokens = 16384`。
  - **`xhigh` (`xhigh_160k`)**：`enable_thinking = true, preserve_thinking = true, reasoning_effort = "xhigh"`（注入 Qwen 原生 `xhigh` 深度推理系统指令），单轮思考上限 `thinking_budget_tokens = 8192`，单轮生成上限 `max_turn_tokens = 24576`（预留完整 `16384` 代码生成空间，同时防止单轮过度思考耗尽 `160k` 多轮追加上下文，最大化有效提交完整度）。
  - **`none` (`none_160k`)**：`enable_thinking = false`，单轮生成上限 `max_turn_tokens = 16384`。

---

## 256 卡评测配置

原部署使用 32 个八卡节点。生成、渲染与官方评分的配置如下。

1. **跨模式 256 卡统一推理池（64 × TP4 vLLM 实例共享池）**：
   `medium_160k` 与 `xhigh_160k` 共享同一份 RL Step-60 权重与 `163840` 上下文配置（仅请求级 `chat_template_kwargs.reasoning_effort` 与 `thinking_token_budget` 不同）。32 节点 × 2 个 TP4 实例（共 64 个实例、256 张 H800）共同消费同一个跨模式原子队列（`3,110` 条有效任务），彻底消除分半部署时快模式提前结束导致的 128 卡空转。
2. **高并发异步轨迹与渲染/推理深度重叠**：
   单实例 `max_num_seqs = 24`（全集群 `1,536` 并发生成槽位，0 KV 抢占），单节点开启 `actor_concurrency = 64`（全集群 **`2,048` 条多轮轨迹并发**）与 `render_concurrency = 24`（全集群 **`768` 路并发沙箱渲染**），在轨迹等待 Blender/浏览器渲染时自动填满 GPU 推理批次；新轨迹按**节点内最少活跃轨迹粘性路由**绑定本地 TP4 实例，兼顾负载均衡与 100% Prefix Cache 命中率。
3. **LPT（最长耗时优先）全局任务调度**：
   按 `xhigh` 长视频/3D Blender $\rightarrow$ `medium` 长视频/3D Blender $\rightarrow$ 网页/图表 $\rightarrow$ 快速单图 VFIG SVG 严格降序排列任务队列，重型多轮视频与 3D 样本在 $t=0$ 立即铺满 256 卡，尾部由轻量 SVG 平滑填平，消除长尾单卡等待。
4. **流式双 DINO 原生计分 + 节点本地 `/tmp` 编译与沙箱缓存复用**：
   每节点 `score_daemon.py` 常驻 `cuda:0` 实时流式计算已完成轨迹的 `DINOv2-L` 与 `DINOv3-L` 分数，生成结束即完成全部原生指标；自动复用 `/tmp` 下的 Triton/Inductor/vLLM 编译缓存与只读沙箱镜像。
5. **256 卡动态抢占式官方六集评分池（`fast_official_scorer.py`）**：
   全部 32 节点 × 8 卡 = 256 个独立 GPU 评分进程通过共享文件系统上的原子目录锁动态抢占 `medium` + `xhigh` 共 `322` 个官方评分分片（优先启动 `3dharnessbench` 24 并发 Blender 与 256 个细粒度 `video` 分片，`render_videos.py` 帧池并发提升至 `8`），Rank 0 同步运行 32 并发 `DrawAI` 官方 9 项客观规则评估。

---


## 执行与产物

按[多节点指南](harness_v1_eval/README.zh-CN.md)依次执行准备、生成、官方评分与汇总。`--output` 应为所有节点可见、尚不存在的目录。可选 `--modes none medium xhigh`。产物包括：

- `inputs.jsonl` 和 `inputs/`：全部记录的索引与 1,555 份可用输入的归档。
- `campaign_summary.json`：各模式终态、原生 DINOv2-L、DINOv3-L、混合分数与官方指标汇总。
- `<mode>/reports/progress.json`、`<mode>/reports/progress.md`：逐评测集的覆盖率和指标；`<mode>/official_drawai_rules/summary.json` 为 DrawAI 九项客观规则结果。

[官方指标与覆盖率](docs/metrics.zh-CN.md) · [DrawAI](docs/drawai.zh-CN.md) · [视频数据与历史工作流](docs/evaluation.zh-CN.md) · [160k 配置](docs/160k.zh-CN.md)

## 主模型评测日志

[Hugging Face](https://huggingface.co/Skywalker0410/CodingDINO-evallog) · [ModelScope](https://www.modelscope.ai/models/Skywalker0410/CodingDINO-evallog)
