# 指标、覆盖与适配边界

[English](metrics.md) | **简体中文**

辅助 DINO 与官方指标分开保存，不能混在同一列或声称同一口径。所有 scorer 只读取显式有效提交的源码；不拿未提交的历史 render 补交，不按奖励挑选候选。工具调用次数、有效提交率、执行成功率、官方指标覆盖分别统计。

| 评测集 | 官方计分入口/指标 | 本地适配与比较边界 |
|---|---|---|
| 3DHarnessBench | Single-view；Chamfer、Betti、Uni3D、SigLIP2、DINOv2、DINOv3、usage | 固定100题、官方相机/渲染/聚合。Single-view指agent输入，不代表所有官方图像指标只看输入那张图；查看锁定源码中的相机和视图聚合。适配本地模型路径、离线依赖、失败标记/计数与运行审计。 |
| CC-HARD | TreeBLEU、TreeROUGE、CLIP、MAE、VisualScore及block/text/position/color/visual_clip | 调用LaTCoder/naturalcc官方函数；GT和提交HTML均用同一浏览器重渲染。补丁修复本地浏览器等待/错误处理/参考尺寸，须随成绩披露。 |
| VFIG | SSIM、LPIPS、DINO、CLIP、SigLIP、VisualSim、Clean；all/ID/OOD | 固定官方代码，按样本加权；公开各指标有效样本数。 |
| AnimWeb | static structure/text/color/CLIP；animation position/size/velocity/CLIP | 显式提交代码重渲染30FPS，调用官方关键帧/时序流程；不把2FPS的harness反馈替代官方视频。 |
| Compass v2v | ES、TC、TQ、AQ、MS、L_TVA、G_TVA、SA、AF、MF | 固定官方脚本；本地权重和依赖兼容补丁；官方 693 条中只有 525 条输入可用，缺失的 168 条不参与实际推理。不同指标可能有不同可定义域，逐指标披露覆盖。 |

运行中 auxiliary DINOv2-large 是 agent渲染与目标的相似度，视频按2FPS时刻采样再平均；不同视频时长导致帧数不同，不能与官方视频算法得分混用。本仓库汇总表不再额外输出“执行失败记0的全体均值”，遵循当前报告要求；保留执行成功与未提交计数，官方自身定义的ES等指标不删除。

## 如何判断评测完成

1. 冻结cohort中每条记录都有终态 receipt；缺失输入的记录不是轨迹。
2. 有效提交与导出源码SHA匹配，视频30FPS render receipt与该SHA匹配。
3. CC/VFIG逐样本结果无重复，分片并集严格等于cohort，不能用部分分片冒充全集。
4. 3D有evaluation_run与final_metrics及所有组件文件；按官方字段报告覆盖。
5. 视频官方组件输出齐全；候选执行失败、基础设施/评分器错误和算法域错误分别保留。域错误需要原始诊断支持，不能见到异常就认定“模型失败”。

`collect.py`发布的是progress与原始指标聚合，不替代完整人工错误审计。错误未解决/未归类时状态保持非最终。目录 `locks/adapter-provenance.json` 保留历史接入版本的来源哈希；`patches/`保留确切改动，避免把本地适配误称为未修改官方实现。
