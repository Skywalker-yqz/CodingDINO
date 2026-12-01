# DrawAI-Bench 接入

[English](drawai.md) | **简体中文**

论文：[DrawAI](https://arxiv.org/abs/2608.00548)；数据：[DrawAI-Bench-Lite](https://huggingface.co/datasets/caopu/DrawAI-Bench-Lite)；[官方评测说明](https://github.com/Renaissance-Mind/DrawAI/blob/75790ed231a0f064cfbbe3e28d0db632234777eb/docs/zh-CN/evaluation.md)。

采用官方代码固定的数据 v2.0.0，revision `711808882430bb59526e89218f6621baa1dda4d0`；官方代码 commit `75790ed231a0f064cfbbe3e28d0db632234777eb`。四类各20张，共80张；保留原始PNG与元素标注JSON，不重复保存含相同图像的Parquet。

```bash
mkdir -p receipts
python download.py drawai_bench --workers 12
python prepare.py drawai_bench
uv sync --locked --extra evaluation --no-dev --project repos/DrawAI
repos/DrawAI/.venv/bin/drawai-dataset verify --local-dir data/vision2code/img_to_svg/drawai_bench/raw
```

数据位于本目录下的 `data/vision2code/img_to_svg/drawai_bench/`，沿用 `full/`、`subset32/`、`raw/` 分类。subset32使用既有seed20261110，在全部官方ID上随机采样，与生成成功率无关。逐文件下载回执、哈希和子集ID均保留。

`configs/benchmarks-drawai.yaml` 选择80条；`benchmarks-drawai-subset32.yaml` 选择32条；`benchmarks-six.yaml` 包括原五集及DrawAI。沿用任务级通用img2svg提示，不按本评测集增加提示。GT标注只保留在 `private_references`；harness的输入allowlist仅输出原图，不包含GT文本、元素或框。

统一辅助指标仍为白底、完整448×448的DINOv2-L。官方指标独立计算：9项确定性规则指标、30项VLM rubric，以及依官方代码聚合的还原性、可编辑性和总体分数。官方渲染使用Chromium和标注画布；它与统一448分辨率的DINO是不同协议。

已有最终SVG按0001.svg至0080.svg导出后：

```bash
repos/DrawAI/.venv/bin/drawai-evaluate --dataset data/vision2code/img_to_svg/drawai_bench/raw --svg-dir /absolute/predictions --output-root /absolute/scores --rule-only
```

去掉 `--rule-only` 才会运行rubric裁判。完整评分还需要官方要求的Codex SDK、可用裁判模型及认证；规则分数不能冒充完整39项或Overall。未完成、未定义和基础设施失败不补0；模型未提交另计有效率。每个指标名称各占一列、模型各占一行，避免混合不同聚合方式。

三组RL使用固定128条验证的自身reward选择最佳权重，不能用训练批次reward代替。完整验证reward严格低于0.2时停止对应实验，随后运行所选权重的六集评测。否则训练到100步再选最佳权重。原始27B、DS non-thinking、DS high75补跑新集；原五集历史基线保留原harness标签。已完成DINOv2 step45五集评测，额外补DrawAI。

实际固定版本的聚合差异：论文描述Overall为Fidelity与Editability等权均值；发布代码`scores.py`先对每个候选的所有适用指标等权平均，再对候选平均并乘100。本接入保留发布代码原始聚合，明确标注与论文描述不同；不自行改分。官方代码默认裁判为gpt-5.6-sol/high，论文描述为Ultra，比较时也需要保留此标签。

当前root容器使用现有Chromium；通过`scripts/drawai_chromium.sh`补root所需启动参数，设置`DRAWAI_CHROMIUM_REAL`为现有浏览器路径，再将`DRAWAI_SVG_RENDERER_BROWSER`指向wrapper。未修改官方评分源码或几何/像素算法。

`adapters/score_drawai.py`接受既有`export_submissions.py`生成的不可变提交index。`--rule-only`只计算9项；默认完整39项。每样本原始值、方向、各指标有效数和官方原聚合分别保存，未适用项为null。
