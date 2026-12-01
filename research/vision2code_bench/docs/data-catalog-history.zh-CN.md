# vision2code_bench

[English](data-catalog-history.md) | **简体中文**

统一管理视觉输入到代码的 **6 个 benchmark 家族、7 个原始数据入口和 1 个 animation2web 同源任务入口**。本目录是数据准备与协议目录，不是把不同 benchmark 的指标、渲染器或 harness 改成同一个评分协议。

本页记录早期数据目录。当前正式六集中的 Compass 使用全量官方元数据 693 条，其中 525 条输入可用于评测；另见[正式流程](../README.zh-CN.md)。运行 audit.py 后可查看本地生成的 `receipts/audit.json`。

| 一级分类 | 家族 / 数据入口 | 输入 → 输出 | 全集定义 | 优先级 |
|---|---|---|---|---|
| video2code | Animation2Code | Web 动画视频 → HTML/CSS/JS（含 2D、CSS 3D/WebGL 表现） | 官方 test，214；不混入 769 train / 86 val | 正常 |
| video2code | animation2web（Animation2Code 同源入口） | 动画视频 → HTML/CSS/JS 网页动画 | 同一官方 test 214，随机子集 32；不计为独立数据集 | 正常 |
| video2code | 4DCodeBench | 合成 / 真实视频 → 动态三维场景程序及官方 world 产物 | 100 synthetic + 100 real | 正常 |
| video2code | Code2Video-Compass V2V | 文字指令 + 视频片段 → Remotion/HTML/SVG/Canvas/Three.js 完整视频 | 早期公开预览的 60 条 V2V；正式评测数据另存于 `compass_official_full` | **候选，待定** |
| vision2code / img_to_3d | 3DCodeBench | 单图 → Blender Python | 官方 212 类、规范 seed | **优先** |
| vision2code / img_to_3d | 3DHarnessBench | 单图 → Blender Python；另保留多视角/主动观察协议所需 GT | 官方完整 100；不是旧实验的 90 题交集 | **优先** |
| vision2code / img_to_web | CC-HARD | 复杂网页截图 → HTML/CSS | 官方 128；HF split 虽叫 train，本目录仅作评测 | 正常 |
| vision2code / img_to_svg | VFIG-Bench | 科学图表 / 示意图 → SVG | 400 ID + 198 OOD，保留官方 config 标签 | 正常 |

## 目录与数据位置

该历史数据布局位于用户挂载的目录中。令本目录下的 `data/`、`sources/` 和 `receipts/` 指向相应资源。

```text
vision2code_bench/
├── README.md
├── download.py                 # 按固定 HF commit 下载，校验文件大小及 SHA256/Git blob
├── media.py                    # 官方外链视频下载、官方裁剪/处理
├── prepare.py                  # 统一清单、按 ID 固定抽样、输入与 GT 分离
├── audit.py                    # 全集/子集、文件完整性、输入可解码检查
├── catalog.json                # 分类、源、协议、兼容性
├── data/
│   ├── video2code/
│   │   ├── animation2code/
│   │   ├── animation2web/       # 同源任务入口，raw 链接复用
│   │   ├── 4dcodebench/
│   │   └── code2video_compass_v2v/
│   └── vision2code/
│       ├── img_to_3d/{3dcodebench,3dharnessbench}/
│       ├── img_to_web/cc_hard/
│       └── img_to_svg/vfig/
├── sources/                    # 官方代码快照，不运行其模型生成入口
├── papers/                     # 官方论文 HTML 原文
└── receipts/                   # 下载清单、源版本、哈希、缺失/错误与校验报告
```

每个 benchmark 下：

```text
raw/                           # 发布方原始文件，原样保留
materialized/                  # 从 parquet 解出的图片/代码或外链视频片段
full/
  manifest.jsonl               # 全部公开评测 ID，失败和缺失也保留
  ids.json
  samples/<id>/
    input/                     # 只含允许给生成模型看的媒体及指令
    private/                   # 参考代码、几何、标注、其他视角等
    sample.json
subset32/
  manifest.jsonl
  ids.json
  samples/<id>/                # 指向 full 中相同样本，不重复大文件
summary.json                   # 题数、就绪数、缺失、子集种子与哈希
```

`manifest.jsonl` 中路径相对统一 `data/` 根目录。`inputs` 才是 actor 输入；不能把包含 `private_references` 的完整记录直接拼给模型。主清单只是一份离线索引，不代表文件系统隔离已配置完成。

## 全集和随机子集

各入口独立以 `random.Random(20261110).sample(sorted_ids, min(32, N))` 抽样；不按下载成功、容易程度或得分筛选。不完整样本保留 ID 和缺失原因，不能换题。

VFIG 的 32 题从 598 个 ID/OOD 合并 ID 中均匀随机抽取，记录各自来源，正式汇报应分别统计 ID 和 OOD。4DCodeBench 的 32 题从 200 个 synthetic/real ID 中抽取。3DCodeBench 与 3DHarnessBench 各有独立的 32 题子集。

Code2Video-Compass 的 `full/` **只表示早期公开预览集的全部 60 题**，不表示论文 693 题已下载；其 `summary.full_scope` 明确标记此限制。V2V 是“将参考片段融入指令要求的完整视频”，不等价于逐帧复刻整段源视频。参考 URL 和精确片段区间同时保存。

## 原始协议与当前 harness 接入边界

`animation2web` 按任务方向新增，复用 Animation2Code 官方 test 集与相同的固定 32 题。它有独立清单和目录，原始视频及 HTML 不重复存储；没有增加独立样本，汇总时不能与 Animation2Code 重复计数。当前是评测数据入口，HTML 动画运行及官方指标适配尚未实现。可用 `python prepare.py animation2web` 重建。

- **3DCodeBench**：保留官方 `3DCodeBench/` 代码和 `3DCodeBench_ModelLogs/inputs/` 图片，默认单图 `Image_005.png`。不使用 3DCodeData 的其他 seed 替代规范评测对象。
- **3DHarnessBench**：默认单图彩色 `Image_005.png`；其余彩色/灰模视角及 GLB 放 private。Multi-view、ActiveVisual 和 Full3DInteraction 是不同设置，不能混入单图指标。两套 3D benchmark 输入与 GT 不互换；既有实验 F/DINO 口径也不能冒充官方所有指标。
- **Animation2Code**：保留官方 HTML 与原始动画视频；官方主指标包含 DreamSim+DTW 外观相似度和 CoTracker3 时间相似度。只下载 test。当前 vision2code 的视频任务接入主要是 SVG/Three.js，HTML 动画需要单独运行时适配，不能直接声明已支持官方协议。
- **4DCodeBench**：100 份合成 world 保留官方压缩 HDF5；运行评分前可调用 `sources/4dcodebench/scripts/download_data.py` 中 `unpack` 解包。真实动态 mask 是 GT。官方预计算估计是可再生成的约 53GB 可选评分缓存，不是本次必须重复下载的输入/GT；评分模型权重、容器和 agent 运行不在本次下载范围。现有静态 Blender harness 不等价于此动态 world 协议。
- **CC-HARD**：原始截图作为输入，HTML 作为 private GT，保存原图尺寸。没有把参考 HTML 里的远程资源自动授权给 actor，也未宣称复杂网页完整运行依赖已补齐。
- **VFIG**：ID 发布数据只有 SVG，因此用 CairoSVG 原始尺寸、白底生成派生输入 PNG；不修改原始 SVG。OOD 保留官方输入图片。两条例外保留派生收据：`id_0130` 的 XML 注释含非法 `--`，仅在渲染副本移除注释；`id_0329` 的 Cairo 矩阵错误用 resvg 渲染原始 SVG。原始 GT 均保留。不同字体/渲染器可能改变输入像素，本地派生输入须单独标记；这两个 ID 未落入固定 32 题子集。
- **Compass**：保持 Remotion 等官方输出协议和全部指令/QA，未将其改成纯 SVG 或单场景 Three.js。QA 留在 private；actor 可读取 prompt 和参考片段。

## 复现

```bash
# 工作目录：当前 vision2code_bench
python download.py 3dcodebench 3dharnessbench animation2code cc_hard vfig compass --workers 4
python download.py 4d_real 4d_synthetic --workers 6
# 使用数据盘 runtime/bin/python，依赖见 receipts/dependencies.log
python media.py 4d_real --workers 3
python media.py compass --workers 6
python prepare.py 3dcodebench 3dharnessbench animation2code 4dcodebench cc_hard vfig code2video_compass_v2v
python audit.py
```

运行 `media.py` / `audit.py` 需要本次数据盘 runtime 中的 FFmpeg/FFprobe。下载过程中遵守上游 Retry-After；已校验文件可复用。完整性状态以 `receipts/audit.json` 和每项 `summary.json` 为准，不能仅凭目录存在认为下载完成。

## 官方来源

- [Animation2Code 数据](https://huggingface.co/datasets/anim2code/dataset)、[论文](https://arxiv.org/abs/2606.28593)、[代码](https://github.com/anya-ji/animation2code)
- [4DCodeBench](https://github.com/4DCodeBench/4DCodeBench)、[真实集](https://huggingface.co/datasets/4DCodeBench/Dataset-Real-World)、[合成集](https://huggingface.co/datasets/4DCodeBench/Dataset-Synthetic)
- [Code2Video-Compass 数据及 preview 发布说明](https://huggingface.co/datasets/code2video-compass/Code2Video-Compass)、[代码](https://github.com/code2video-compass/Code2Video-Compass)
- [3DCodeBench 数据](https://huggingface.co/datasets/YipengGao/3DCode)、[论文](https://arxiv.org/abs/2606.01057)
- [3DHarnessBench 数据](https://huggingface.co/datasets/lingada/3DHarnessBench)、[论文](https://arxiv.org/abs/2609.06535)
- [CC-HARD](https://huggingface.co/datasets/xcodemind/CC-HARD)
- [VFIG 项目](https://vfig-proj.github.io/)、[正式 benchmark](https://huggingface.co/datasets/QijiaHe/VFIG-Bench)

数据许可证随各 `raw/README.md` 保留，不给这些来源套用统一的新许可证。
