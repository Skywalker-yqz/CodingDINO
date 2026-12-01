# 完整评测流程

[English](evaluation.md) | **简体中文**

当前六项 v1 评测见[评测指南](../README.zh-CN.md)。以下 v2 命令在 `research/vision2code_bench` 下执行，仅适用于提供历史 `research/svg_agentic_rl` 的独立旧 checkout；在本地配置中令 `nemo_rl` 指向它。所有 run/output 路径必须是所有节点可见的绝对路径。正式运行前编辑 `configs/local.example.json` 和`harness.example.json`、`launch.example.json`：运行时路径、tokenizer、scoring_python 必须与实际环境相符。历史流程中可通过 `--harness-config` 和 `--launch-config` 传入编辑好的副本。prepare_run 会重写数据路径、DINO路径、endpoint、model、system_prompt；其余模板字段保留。

## 1. 固定源码、数据和环境

```bash
python scripts/doctor.py --config configs/local.example.json
python scripts/bootstrap_repos.py --config configs/local.example.json
# 已有官方克隆与权重时可增加 --local-source /absolute/validated/repos
```

固定官方版本见 `locks/official-repos.json`；适配补丁不是上游原始代码，详见 `docs/metrics.md`。下载/准备数据的旧入口是根目录 `download.py` / `prepare.py`，参数用 `--help` 查看。全量配置直接读取已准备好的共享数据；不要用历史目录中的 Compass preview60 覆盖 full693。

## 2. 冻结两个生成 run

```bash
python scripts/prepare_run.py --config configs/local.example.json --kind images \
  --output /shared/eval/high_images --model deepseek-v4.1-flash-1017 \
  --endpoint http://POOL:31541/v1/chat/completions --effort 75
python scripts/prepare_run.py --config configs/local.example.json --kind videos \
  --output /shared/eval/high_videos --model deepseek-v4.1-flash-1017 \
  --endpoint http://POOL:31541/v1/chat/completions --effort 75
```

生成 `source/RL/`（Git已提交版本）、`source_manifest.json`、`harness.json`、`launch.json`、`cohort.json`。输出目录必须不存在，防止覆盖历史轨迹。NemoRL中的未提交修改不会混入；Gym固定commit记录在manifest，运行中不要修改共享依赖。非思考使用 `--no-thinking`，low使用 `--effort 25`。

## 3. 跨数据集统一队列生成

```bash
export SVG_OPENHANDS_RUNTIME=/absolute/runtime/with-agent-venv-and-OpenHands
python scripts/run_campaign.py --runs /shared/eval/high_images /shared/eval/high_videos \
  --output /shared/eval/high_campaign \
  --endpoint http://POOL:31541/v1/chat/completions \
  --concurrency 128 --render-concurrency 32 --distributed
```

以上命令在8个执行节点各运行一次，调度器注入 `SOFY_NODE_RANK=0..7`、`SOFY_NUM_NODES=8`；模板 expected_nodes=8。每节点128条轨迹/32个render槽，不是全局128；两个run共享队列，原子目录claim保证不重复领取。单节点调试需将 launch.expected_nodes 改为1，取消 `--distributed` 并降低并发。池配置和32 endpoint资格检查由服务部署方负责；NemoRL 的 `evaluation.inference_pool` 提供兼容入口。

100次模型生成、100次工具调用、6次render、128K context；无episode时间上限，不因超时自动提交。finish校验失败将错误返回agent，允许修复再提交；成功finish立即终止。system/user prompt按任务类别定义，不为某个数据集另调prompt。每条终态结果位于 `results/samples/<sample_id>/result.json`；`pending_scoring` 不是指标完成。

## 4. 官方评分（可与生成同时启动）

创建 `/shared/eval/runs.json`：

```json
[
  {"kind":"images","run":"/shared/eval/high_images","mode":"ds_high75"},
  {"kind":"videos","run":"/shared/eval/high_videos","mode":"ds_high75"}
]
```

```bash
python scripts/launch_scores.py --config configs/local.example.json \
  --runs /shared/eval/runs.json --output /shared/eval/scores/ds_high75 \
  --job-name YOUR_SOFY_JOB --receipts /shared/eval/submission-receipts
```

默认分片：CC8、VFIG16、视频8、3D1；每节点1GPU。视频shard共用一次从提交源码重渲染的30FPS视频，随后算AnimWeb/Compass。worker逐步导出已完成的生成结果，可提前渲染，正式聚合等待完整cohort。提交凭证已存在时拒绝再次提交。

其他调度器可直接调用：

```bash
python scripts/score_worker.py --config configs/local.example.json \
  --run /shared/eval/high_images --output /shared/eval/scores/ds_high75 \
  --model ds_high75 --benchmark cc_hard --rank 0 --world-size 8 --wait
```

rank/world必须覆盖所有互斥分片；CC/VFIG用images run，video用videos run；3dharnessbench固定world=1，内部16并行。首次运行前必须bootstrap官方仓库。3D官方agent目录按Qwen/DS选择标签；模型身份及具体checkpoint始终由外层output和冻结manifest记录。

## 5. 汇总与审计

```bash
python scripts/collect.py --runs /shared/eval/runs.json \
  --scores /shared/eval/scores/ds_high75 --output /shared/eval/report
```

报告分开显示处理记录、有效提交、执行/指标覆盖及官方指标。均值按逐样本加权，不能直接平均不同大小shard的均值。统计口径和缺失情况必须随成绩一起保留；工具/基础设施失败不可偷记成正常低分。Compass少数样本可能落在算法无定义域（无可跟踪点等），需逐样本审查原始error后再标记为已审计，不能自动宣称final。新增实验输出独立目录，不回写既有正式成绩。

## 从公开源准备本次两个视频全集

使用带 `huggingface_hub` 的下载环境，视频裁剪需要配置中 FFmpeg 同目录的 ffprobe 和装有 yt-dlp 的 `python`。锁定的 HF revisions 在 `locks/video-data-sources.json`，不要自动换成main。

```bash
python scripts/download_videos.py --config configs/local.example.json --benchmark animweb
python scripts/download_videos.py --config configs/local.example.json --benchmark compass
python scripts/acquire_compass_media.py --config configs/local.example.json --workers 12
python scripts/prepare_video_manifests.py --config configs/local.example.json
```

Compass 下载官方元数据并不等于视频可用；acquire按官方时间区间下载/裁剪，只有URL与区间完全相同才复用旧缓存。公开站点限制可能导致可用数量变化，实际严格复现需保留六集评测的525条可用 Compass 媒体的冻结副本和cohort哈希。缺失样本不会换题。已有正式数据时不要在评测运行过程中重建manifest。

基础设施补跑可用 `V2C_RECOVERY_OVERRIDES=/absolute/overrides.json` 显式映射原receipt到补跑receipt。两份文件均校验SHA和样本/输入/prompt身份；只允许替换原infrastructure_error，补跑成功或正常未提交都接纳，不按质量筛选。原receipt永久保留；已有worker需停止后清理对应失败导出状态再启动，不能只改环境变量而保留旧缓存。

完整 SFT 评测的独立恢复可用以下流程，`--qualification` 指向已完成真实 Blender
前后对照的目录（包含 `verified.json` 和 `candidate/source`）：

```bash
python scripts/prepare_fulltrace_infrastructure_recovery.py \
  --source-root /shared/full-evaluation --root /shared/infra-recovery \
  --qualification /shared/blender-qualification --nodes 1
python /shared/infra-recovery/ops/recover_fulltrace_infrastructure.py \
  --source-root /shared/full-evaluation --root /shared/infra-recovery
```

准备阶段不提交 GPU，冻结源文件只允许三个已验收的 Blender 文件发生变化。
恢复调度等待所有原生产者 `SUCCEEDED`、全 cohort 都有最终记录后再运行。
仅有明确 infrastructure 诊断的 `infrastructure_error` 会补跑；正常提交、
正常未提交、context 耗尽和缺失输入全部按原记录复用。原结果不覆盖，单独保存
重试名单和每条原 receipt 的 SHA。恢复保持权重、完整 harness、cohort 不变，
节点数可以缩小，评分分片数同步调整；所有官方指标仍按完整 cohort 汇总。

旧 SFT 训练监控器 `scripts/train_medium_after_evaluation.py` 可用 `--training-python` 指定训练和 checkpoint 监控进程的 Python 环境，默认使用调用者的解释器。
