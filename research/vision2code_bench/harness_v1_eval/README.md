# Distributed evaluation with Vision2Code Harness v1

**English** · [简体中文](README.zh-CN.md)

Use this runner to evaluate a frozen six-benchmark cohort in one or more thinking modes. Each node serves two TP4 vLLM replicas on eight Hopper GPUs (CUDA compute capability 9.x). The actor calls the same Harness v1 implementation used for training and inference. The default 32-node allocation runs 64 replicas. [Benchmark guide](../README.md) · [Harness source](../../vision2code_agentic_rl/src/vision2code_agentic_rl/harness/vision2code_harness_v1/)

## Prepare paths and inputs

Run the examples from the repository root. Use a shared filesystem with identical paths on all nodes. Supply the external data, weights, environments and sandbox assets before launching workers. On each generation and scoring node, set `NEMO_RL_UID_GID_POOL_CONFIG` to your sandbox identity-pool configuration. [Sandbox identity pool](../../../docs/vision2code-identity-pool.md)

| Argument | Input |
| --- | --- |
| `--cohort` | Frozen JSON array of 1,723 benchmark rows. Keep the published cohort IDs, target prompts, asset hashes and availability flags. Point `input_path` and any `allowed_assets[*].path` to your local copies. Workers read these paths throughout evaluation. |
| `--model-weights` | Exported HF model directory with the matching tokenizer on shared storage. |
| `--paths` | A copy of [paths.example.json](paths.example.json) with the absolute paths below. |
| `--official-config` | A copy of [local.example.json](../configs/local.example.json) describing official repositories, datasets, model caches, interpreters and tools. Relative entries here resolve against the benchmark source directory. |
| `--gdn-export-root` | For an export with a separate native GDN delta, supply the directory containing `export_completed.json`, `native_gdn_norm_delta.safetensors` and `gdn_worker_checks/rank_000.json`. Set `--checkpoint-step` to the receipt's step (default 60). Omit the directory for a self-contained HF model. |
| `--runtime-reuse`, `--cc-asset-cache` | Optional runtime reuse JSON to copy into the campaign and optional CC-HARD asset manifest for official scoring. |
| `--output` | New campaign directory. Preparation freezes the source, writes configs per mode and links or copies available inputs into `inputs/`. |

In `paths.example.json`, `context_tokenizer` selects the compatible tokenizer. `shell_base`, `render_base`, `blender_jail`, `pythoncode_base` and `threejs_asset` select the analysis shell, web/SVG renderer, Blender 5.0.1 jail, Python renderer and Three.js module. Preserve the runtime layouts expected by each profile.

Set `ffmpeg_bin` to the **directory** containing FFmpeg. Set `dino_model` and `dinov3_model` to the local scoring weights. The supervisor and native scorer use `scoring_python`. The actor uses `agent_runtime/agent_venv/bin/python`, the OpenHands checkout under `agent_runtime` and the fonts and libraries under `cairo_root`. The inference servers use `vllm_python` and `vllm_learner_packages`. Supply the native library directories in `scoring_library_paths` and `vllm_library_paths` as JSON arrays. Install `uv` on the nodes' PATH or export `V2C_UV_BIN` with its absolute executable path on every launch node.

Each cohort row contains `benchmark`, `sample_id`, `original_id`, `modality`, `output`, a string `input_path`, a boolean `input_available`, and `input_sha256` (SHA256 of the available input bytes, or JSON `null` for a missing input). Available rows carry the resolved `user_prompt` and can include `task_instruction` and permitted assets. For a video delivered with read-only instructions, the stored prompt must end with the original instruction suffix expected by the harness. Of the 693 entries in `code2video_compass_v2v`, the official inputs are available for **525**. Keep the other 168 rows with `input_available: false`. They receive `missing_input` receipts and generate no model requests. Across the six benchmarks, each mode queues 1,555 available inputs.

Set `V2C_RL_DEPENDENCIES` to your shared Gym, Megatron-Bridge and Automodel workspace parent before campaign preparation if they are outside `3rdparty/`. The frozen checkout links to those same workspaces. Generation uses `ffmpeg_bin/ffmpeg` and `ffmpeg_bin/ffprobe` explicitly. Official scoring uses the `ffmpeg` executable from the scorer configuration and `ffprobe` alongside it. Other tools keep their usual PATH lookup order.

## Generate, score and collect

Replace the example locations with your own. Prepare the campaign once.

```bash
EVAL=research/vision2code_bench/harness_v1_eval
CAMPAIGN=/path/to/shared/new-campaign
python3 "$EVAL/prepare_campaign.py" \
  --output "$CAMPAIGN" --cohort /path/to/cohort.json \
  --model-weights /path/to/exported/weights \
  --paths /path/to/paths.json --official-config /path/to/local.json \
  --modes medium xhigh --nodes 32 --gpus-per-node 8
```

On each allocated node, set `SOFY_NODE_RANK` to its distinct zero-based rank, `SOFY_NUM_NODES` to the node count, `SOFY_TASK_ID` to the numeric job ID and `CUDA_VISIBLE_DEVICES` to its eight GPUs. A scheduler can supply these values. Run one supervisor per node for each stage. Wait for generation on all nodes before starting scoring, then collect once after scoring finishes.

```bash
RUN="$CAMPAIGN/source/RL/research/vision2code_bench/harness_v1_eval"
bash "$RUN/run_256gpu_node.sh" generate "$CAMPAIGN"
# On all nodes after generation
bash "$RUN/run_256gpu_node.sh" score "$CAMPAIGN"
# Once after scoring
python3 "$RUN/collect_campaign.py" --campaign "$CAMPAIGN"
```

`--modes` accepts `none`, `medium` and `xhigh`. The default 163,840-token context, 100 model calls, 100 tool calls and six renders apply per episode. Medium and xhigh get 4,096 and 8,192 thinking tokens per turn by default. The prepared queue schedules available inputs across modes. Results are grouped in `campaign_summary.json`, each mode’s `native_final_summary.json` and the per-mode `reports/` directories.

## Verify path forwarding

From the repository root, run `python -B tests/parameter_forwarding/test_eval_paths.py -v` with Python 3.12+ and Pydantic 2. The test prepares a synthetic 1,723-row cohort in temporary paths containing spaces, exercises both weight layouts, captures the workers’ process arguments and collects the resulting coverage records.
