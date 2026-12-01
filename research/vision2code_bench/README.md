# CodingDINO evaluation

**English** | [简体中文](README.zh-CN.md)

Evaluate Agentic RL checkpoints on six image-to-code and video-to-code benchmarks with `vision2code_harness_v1`. Prepare the resources below, then follow the [campaign guide](harness_v1_eval/README.md) to generate trajectories, run official scoring and collect results.

## Evaluation cohort

| Benchmark | Target artifact | Official records | Evaluated inputs |
| --- | --- | ---: | ---: |
| [3DHarnessBench](https://huggingface.co/datasets/lingada/3DHarnessBench) | Blender `scene.py` | 100 | 100 |
| [CC-HARD](https://huggingface.co/datasets/xcodemind/CC-HARD) | Web page `index.html` | 128 | 128 |
| [VFIG (ID + OOD)](https://huggingface.co/datasets/QijiaHe/VFIG-Bench) | SVG `result.svg` | 598 | 598 |
| [AnimWeb](https://huggingface.co/datasets/starry1001/AnimWeb-Bench) | Animated web page `index.html` | 124 | 124 |
| [Code2Video-Compass v2v](https://huggingface.co/datasets/code2video-compass/Code2Video-Compass) | Animated web page `index.html` | 693 | **525** |
| [DrawAI-Bench Lite v2.0.0](https://huggingface.co/datasets/caopu/DrawAI-Bench-Lite) | Editable diagram `result.svg` | 80 | 80 |
| **Total** | | **1,723** | **1,555** |

For `code2video_compass_v2v`, the official metadata lists 693 tasks. Inputs were available for 525 at evaluation time. The other 168 have a `missing_input` receipt and receive no model request. Report per-metric coverage separately from the number of evaluated inputs. See the [metric definitions](docs/metrics.md).

## Prepare the evaluator

- **Model and cohort.** Set `--model-weights` to the exported Hugging Face checkpoint, and `--cohort` to the frozen 1,723-row JSON array. Its media and allowed asset paths must be accessible on all nodes. For a Step-60 export with a separate native GDN RMSNorm delta, supply the export directory with `--gdn-export-root`. The worker restores the 48 GDN normalization tensors and checks their hashes. See [Agentic RL](../vision2code_agentic_rl/README.md) for native checkpoints.
- **Runtime.** Copy `harness_v1_eval/paths.example.json` and configure the tokenizer, sandbox roots, Three.js asset, FFmpeg, model environments and native DINO weights. Pass the copy with `--paths`. See the [campaign configuration](harness_v1_eval/README.md).
- **Official scorers.** Copy `configs/local.example.json` and fill in shared absolute paths. Set `data_root` to the prepared data tree, `repos` to the pinned scorer checkouts, `models` to the offline metric weights, `dinov2_large` and `dinov3_large` to their respective encoders, `runtime_root` to the scorer environments/cache and `agent_runtime` to the agent environment. Configure the FFmpeg and Blender executables, Cairo, CUDA and Torch libraries, and the `nemo_rl` checkout. See [environment setup](docs/environment.md).

From this directory, use the edited scorer configuration both for setup and as `--official-config` in campaign preparation.

```bash
OFFICIAL=/absolute/path/to/local.json
python scripts/bootstrap_repos.py --config "$OFFICIAL"
python scripts/doctor.py --config "$OFFICIAL"
```

Check out the revisions in [the official source lock](locks/official-repos.json) and supply metric weights before scoring. The bootstrap script applies the matching local patches. See [video data preparation](docs/evaluation.md), [DrawAI](docs/drawai.md) and the [historical data catalog](docs/data-catalog-history.md).

## Generation and scoring

The 160k configuration uses 163,840 context and total output tokens, up to 100 model calls, 100 tool calls and six renders. Only a valid explicit `finish` submits an artifact. Sampling uses temperature 0.6 and top-p 0.95, with MTP3 and prefix caching.

| Mode | Reasoning budget per turn | Total generation limit per turn |
| --- | ---: | ---: |
| `none` | Thinking disabled | 16,384 |
| `medium` | 4,096 | 16,384 |
| `xhigh` | 8,192 | 24,576 |

The reference deployment uses 32 eight-GPU nodes with two TP4 vLLM replicas per node. Both thinking modes share a queue of 3,110 available-input tasks. The scheduler prioritizes longer video and Blender tasks. Each node overlaps generation (64 trajectories, 24 render slots) with native DINOv2-L/DINOv3-L scoring. The official scorers consume generated source in a separate stage. They re-render video at 30 FPS and score DrawAI's nine rule-based criteria. See the [160k settings](docs/160k.md).

Choose a new shared `--output` directory and follow the commands in the [campaign guide](harness_v1_eval/README.md). The input archive is indexed in `inputs.jsonl`. Collection writes `campaign_summary.json`, per-mode `reports/progress.json` and `reports/progress.md`, and the DrawAI rule report in `official_drawai_rules/summary.json`.

## Main-model evaluation logs

[Hugging Face](https://huggingface.co/Skywalker0410/CodingDINO-evallog) · [ModelScope](https://www.modelscope.ai/models/Skywalker0410/CodingDINO-evallog)
