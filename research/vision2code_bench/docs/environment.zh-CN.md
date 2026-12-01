# 环境依赖与复现边界

[English](environment.md) | **简体中文**

本仓库是现有集群评测的可审计入口，不包含数据、模型权重、浏览器、Blender 或沙箱镜像。在 `configs/local.example.json` 的副本中填写实际共享路径。`requirements/*.txt` 是实际环境锁定快照，完整 Python 版本和包信息见 `locks/env-*.json`。不要将六套依赖混装到同一环境。

## 基础环境

- Linux、共享可写存储（多个执行节点必须看到同一 cohort、代码、产物和原子目录锁）。
- 控制脚本：Python >=3.12（冻结归档用 tarfile data filter）；Git、Git LFS、uv。SOFY 仅用于本集群提交任务，可换成其他调度器。
- Agent：Python 3.13，`requirements/agent.txt`；历史 v2 运行所用的 NeMo RL checkout 包含 `0d2c0b43fd192996b1fe0f6e952c0343dcc90813`；初始化其固定的 Gym 子模块。`SVG_OPENHANDS_RUNTIME` 指向包含 `agent_venv/` 和 `OpenHands/` 的目录。
- 官方指标：各自 Python 3.12 环境，对应 `requirements/{3dharness,cc_hard,vfig,animweb,compass}.txt`。`runtime_root/<名称>/bin/python` 是脚本使用的解释器路径；3D 的目录名是 `3dharness`。
- 当前 PyTorch/SGLang 含定制 CUDA 构建，版本快照不能代替原基础镜像和 wheels。复制已验证环境或用相同基础镜像与对应 vendor wheels 构建，不能直接把这些版本号改成最新公共版本。

## 渲染依赖

- Gym 的代码执行/渲染运行时：harness 模板中的 `shell_base`、各 `runtime_profiles.*.base`。这些是已构建的受限运行时目录，不是一个普通 pip 环境。
- HTML/SVG/Three.js：Chromium/Playwright、字体、Cairo/Pango、Three.js 固定资源文件，相关系统库放在 `runtime_root/browser_libs` 与 `cairo/lib`。`PLAYWRIGHT_BROWSERS_PATH` 指向既有浏览器。
- Blender 5.0.1（build a3db93c5b259），沙箱 rootfs 与真实二进制分别配置。默认白色背景；harness 512 分辨率、8 samples、2 threads；官方 3D 计分使用独立渲染和原官方相机协议。
- FFmpeg/ffprobe；视频的 agent 输入长边 <=768。harness 反馈和辅助 DINO 按 2 FPS；官方视频指标重新从显式提交源码渲染 30 FPS，不复用稀疏反馈帧。
- Python code 任务需要对应 Python 沙箱与绘图库。即使当前五集不全部用到，通用 harness 模板仍保留该能力。

## 模型权重与离线缓存

`configs/local.example.json` 中 `models`、`dinov2_large`、`dinov3_large` 指向权重目录；各 scorer 使用的精确文件名可通过 `rg 'models|checkpoint|TORCH_HOME|hub' adapters` 核对。至少需要：DINOv2-L、DINOv3-L、CLIP、SigLIP/Uni3D 及其3D点云依赖，VFIG 的 LPIPS/SSIM/CLIP/SigLIP 与美观/清晰度模型，AnimWeb 的对齐模型与 EasyOCR，Compass 的 DOVER、ViCLIP、Qwen embedding、DreamSim、CoTracker 等官方配置所列权重。

`bootstrap_repos.py --local-source <已验证官方repos目录>` 可在同一集群克隆已缓存官方仓库，并连接 AnimWeb `model.pt` 和 Compass appearance 模型目录。没有 local-source 时只安装源码与补丁；仍需按锁定版本官方 README 下载这些权重。脚本默认 `HF_HUB_OFFLINE=1`，不会在正式计分时偷偷更换/下载模型。

模型缓存分别放在 `runtime_root/torch_cache`、`clip_cache`、`easyocr`、`ms-playwright`。修改配置后运行 `python scripts/doctor.py --config configs/local.example.json` 检查基础路径/解释器，并先做小规模端到端验证。路径存在检查不能证明模型内容和 CUDA 算子兼容。

## DS 服务

本次服务使用 SGLang 0.5.23 定制版本、DeepSeek-V4.1-Flash-1017，每副本 TP8/EP8，32 副本共 256 GPU。服务容量 context=262144；agent 的有效上下文限制为131072。服务环境 `SGLANG_MAX_THINK_TOKENS=8192`，单次请求 max_tokens=24576，high effort=75 在 API 中映射为 .75。effort 是思考强度，不是 75K token。

服务端 CUDA/NCCL admission 必须通过，`/v1/models` 必须返回预期模型，确认32个互不重复的已就绪 endpoint 后才启用推理池。32 个 endpoint 每个32个请求槽，共1024。生成任务8个执行节点，每节点128条轨迹、32个render槽，共256个render槽。官方评分额外分配GPU；256卡只指 DS 推理，不包括这些执行/评分卡。
