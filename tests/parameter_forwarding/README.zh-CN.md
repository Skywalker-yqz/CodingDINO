# 路径和启动器回归实验

[English](README.md) · **简体中文**

修改启动脚本、部署配置、任务配置生成器或运行时路径后，可在 CPU 上运行这组实验。实验使用含空格的临时目录和合成输入，从另一个工作目录调用公开入口，核对下游实际收到的文件、参数和环境变量。

在 Linux 仓库根目录激活 Python 3.12 环境，确保 PATH 上的 `python3` 指向该环境。要运行两帧测试视频的实际解码检查，请将 FFmpeg 与 FFprobe 放入 PATH。需要 Bash、Git、PyYAML、Pydantic 2、Pillow、NumPy、Jinja2 和 aiohttp。

```bash
PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover -s tests/parameter_forwarding -v
```

| 流程 | 观测位置 |
| --- | --- |
| `v2c` → Python / uv | 解释器参数、子进程工作目录、临时目录、缓存与模块搜索路径 |
| RL 准备 → 训练 | 13 套预设生成的任务配置、主节点和工作节点的启动参数、actor 注册与 driver 配置 |
| Harness 推理 | 单条与批量任务的输入记录、提示词和配置路径、发往模型端点的请求 |
| 评测准备 → 生成 → 评分 → 汇总 | 冻结目录、worker 启动命令、HF 与原生 GDN 配置、官方评分输入和 Compass 样本覆盖 |
| H800 与 PPU SFT | 数据准备、模型和 tokenizer 路径、learner/worker 注册和部署配置 |
| 历史评测工具 | 自定义 harness 和启动配置、评分环境、训练控制器与检查点观察器使用的解释器 |

实验在进程或 API 边界用替身接收模型推理、GPU 训练、渲染、分布式服务和指标计算请求。评测清单使用 693 条合成 Compass 记录，其中 525 条有输入。实验结束后清理临时任务和回执。
