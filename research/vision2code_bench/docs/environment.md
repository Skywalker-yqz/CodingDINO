# Evaluation environments

**English** | [简体中文](environment.zh-CN.md)

Use shared storage for the cohort, frozen source, outputs and directory locks. Paths in the official scorer configuration must be accessible on all workers. Each benchmark has its own package snapshot in [requirements](../requirements) and Python/package inventory in [locks](../locks). The recorded Torch, CUDA and SGLang versions include deployment-specific builds.

## Official metric environments

The control scripts use Python 3.12+, Git, Git LFS and uv. The agent uses Python 3.13 with OpenHands and NeMo Gym. Place each metric interpreter under `runtime_root/<name>/bin/python` for `3dharness`, `cc_hard`, `vfig`, `animweb` and `compass`. Place the agent interpreter under `agent_runtime/agent_venv/bin/python` with OpenHands under `agent_runtime/OpenHands`.

Fill in the paths in a copy of [local.example.json](../configs/local.example.json). The worker exports `V2C_REPOS`, `V2C_MODELS`, `V2C_DINOV2_LARGE`, `V2C_DINOV3_LARGE` and `V2C_FFMPEG` from this configuration. The patched official 3D and Compass scorers read these variables in their subprocesses. When invoking the patched upstream scripts directly, export the corresponding paths in the same shell.

## Rendering and model assets

- Supply the built shell/browser/Python sandbox roots, Three.js asset and a Blender 5.0.1 jail (build `a3db93c5b259`). Configure the host Blender executable separately for official 3D scoring. The harness uses 512 pixels, eight samples and two threads.
- Place Chromium and browser libraries under `runtime_root/ms-playwright` and `runtime_root/browser_libs`. Include the Cairo/Pango libraries and fonts designated by `cairo`.
- Supply FFmpeg and ffprobe. Agent video input has a 768-pixel maximum edge. Native DINO uses feedback at 2 FPS. Official video metrics use 30 FPS renders of the submitted program.
- Provide the DINOv2-L/DINOv3-L encoders and metric-specific weights, including CLIP, SigLIP, Uni3D, VFIG perceptual/aesthetic models, AnimWeb alignment/EasyOCR and Compass DOVER, ViCLIP, Qwen embeddings, DreamSim and CoTracker. See the checkpoint filenames in [the adapters](../adapters). Torch, CLIP and EasyOCR caches live under `runtime_root/torch_cache`, `clip_cache` and `easyocr`.

The bootstrap script accepts `--local-source` for previously validated repo checkouts and large AnimWeb/Compass assets. Otherwise obtain those assets separately from their pinned upstream sources. Official scorers run with `HF_HUB_OFFLINE=1`. Check paths using `python scripts/doctor.py --config /absolute/path/to/local.json` from the benchmark directory.

The legacy DeepSeek configuration used SGLang 0.5.23, 32 TP8/EP8 replicas, a server context of 262,144 tokens and an agent context of 131,072. The current Qwen evaluation uses the [160k campaign configuration](../harness_v1_eval/README.md).
