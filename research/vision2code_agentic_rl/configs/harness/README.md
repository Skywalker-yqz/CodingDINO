# Vision2Code Harness v1

**English** · [简体中文](README.zh-CN.md)

The harness accepts an image or video and reconstructs it as SVG, HTML, Three.js, a Python chart or a Blender scene. The policy can inspect and patch files, run a shell command, render a candidate, inspect the result, compare images and submit. All model and tool turns remain in the append-only history. Standalone inference and online RL share the same task prompts and agent implementation. [Task prompts](task_prompts.yaml) · [Agent implementation](../../src/vision2code_agentic_rl/harness/vision2code_harness_v1/agent.py)

## Configure the runtime

Run the examples from the repository root. Prepare a Linux agent environment with Python 3.12+, OpenHands, NeMo Gym, aiohttp, Jinja2, NumPy, Pillow, Pydantic 2 and PyYAML. Video decoding uses FFmpeg tools on PATH. For the renderers, provide the prepared shell, browser/SVG/Three.js, Python chart and Blender runtime roots used by your selected profiles. The browser jail requires a root-owned filesystem and libseccomp. Host-side staging needs permission to create device nodes. The runtime roots, weights and media are supplied separately.

Copy [vision2code_harness_v1.yaml](vision2code_harness_v1.yaml) to your own configuration file and set the following paths. Pass the copy via `--config` for inference or the `harness` field in RL settings. Select the original profile unchanged if your layout matches the defaults.

| Field | Default path or purpose |
| --- | --- |
| `shell_base` | `./runtime/sandboxes/shell` for offline shell tools |
| `runtime_profiles.{html,video_html,svg,video_svg,threejs,video_threejs}.base` | `./runtime/sandboxes/web_svg_threejs` for the browser renderers |
| `runtime_profiles.pythoncode.base`, `runtime_profiles.pythoncode.render_base` | Python chart sandbox at `./runtime/sandboxes/pythoncode` and the browser rendering base |
| `runtime_profiles.blender.config.jail` | `./runtime/sandboxes/blender5` using the Blender 5.0.1 contract |
| `threejs_asset` | `./runtime/assets/three.module.js` mounted for local Three.js builds |
| `context_tokenizer` | Local tokenizer matching the endpoint checkpoint, default `./models/Qwen3.5-27B` |
| `task_profiles` | Maps each image/video output class to its configured runtime profile |

`V2C_AGENT_PYTHON` selects the interpreter. `V2C_AGENT_RUNTIME` points to a runtime with `OpenHands/` and `agent_venv/`. The launcher finds Gym under `$V2C_RL_DEPENDENCIES/Gym-workspace/Gym` (default dependency root `3rdparty/`). Set `NEMO_RL_UID_GID_POOL_CONFIG` to your absolute site config. `V2C_HOST_DATASET_ROOT` optionally selects an existing absolute host dataset path that the browser isolation probe checks inside the jail. Its default is the host runtime module file. [Sandbox identity pool](../../../../docs/vision2code-identity-pool.md)

For `./v2c harness python`, `doctor` and `test`, set `V2C_STATE_ROOT` to place temporary files, the XDG cache and the uv cache under your chosen directory. `V2C_UV_BIN` selects uv. The launcher resolves relative interpreter, runtime, dependency and state paths from the directory where you invoke it, before starting the child process. For distributed jobs use absolute shared paths on every node.

For standalone video input, set `V2C_FFMPEG` and `V2C_FFPROBE` to the absolute host executable paths. Unset variables use the corresponding commands on PATH. For single files with spaces or non-ASCII characters in their stem, pass an explicit `--sample-id` using letters, digits, dots, underscores or hyphens and starting with a letter or digit.

## Run the model server

Use a local base model or a Hugging Face export suitable for vLLM. Match the server name to the inference command's `--model`. The default harness sets the context limit to 163,840 tokens. Its standalone profile starts with thinking disabled. Pass `--thinking medium` to enable medium reasoning as in the examples.

```bash
vllm serve ./checkpoints/sft_qwen27b_medium/hf_final \
  --served-model-name Qwen3.5-27B --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size 4 --dtype bfloat16 --max-model-len 163840 \
  --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 --limit-mm-per-prompt '{"image": 160}' --trust-remote-code
```

## Run inference

Select an actual image or video as the input. The harness infers the modality from the file extension. Use `--modality` to specify it explicitly. The default tool budgets are 100 model calls, 100 tool calls and six renders.

```bash
./v2c infer --input /path/to/target.png --task svg \
  --config research/vision2code_agentic_rl/configs/harness/vision2code_harness_v1.yaml \
  --endpoint http://127.0.0.1:8000/v1/chat/completions --model Qwen3.5-27B \
  --thinking medium --output ./outputs/infer_svg

./v2c infer --input /path/to/motion.mp4 --task threejs \
  --endpoint http://127.0.0.1:8000/v1/chat/completions --model Qwen3.5-27B \
  --thinking medium --output ./outputs/infer_threejs
```

For batch inference, write one record per line to a JSONL file. Provide unique sample IDs. You can add `task_instruction` to a row. Paths in the JSONL are read relative to the launch directory if they are not absolute.

```jsonl
{"sample_id":"case_01","input_path":"/path/to/ui.png","task":"html"}
{"sample_id":"case_02","input_path":"/path/to/chair.png","task":"blender"}
{"sample_id":"case_03","input_path":"/path/to/motion.mp4","task":"svg"}
```

```bash
./v2c infer --input-jsonl /path/to/samples.jsonl \
  --endpoint http://127.0.0.1:8000/v1/chat/completions --model Qwen3.5-27B \
  --thinking medium --concurrency 8 --render-concurrency 8 --output ./outputs/infer_batch
```

The inference runner writes each batch result to `samples/<sample_id>/` under the output directory. Single inputs write directly to the output directory. Read `result.json` for the submission status and entrypoint, `submitted/` for the source and available rendered PNGs, and `episode/` for model and tool history. A rerun reuses an existing result, so choose a fresh directory when changing the model or sampling settings. [Training](../../README.md) · [Benchmark evaluation](../../../vision2code_bench/README.md)

[Run the path forwarding tests](../../../../tests/parameter_forwarding/README.md)
