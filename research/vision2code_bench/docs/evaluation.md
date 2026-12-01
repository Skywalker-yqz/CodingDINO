# Input preparation and archived evaluation workflows

**English** | [简体中文](evaluation.zh-CN.md)

For the current six-benchmark Qwen evaluation, follow the [Harness v1 campaign guide](../harness_v1_eval/README.md). Run the commands below from `research/vision2code_bench`.

## Public video inputs

Set `data_root` and the FFmpeg executable in a copy of [local.example.json](../configs/local.example.json). The download environment needs Hugging Face Hub. Put ffprobe and a Python interpreter with yt-dlp beside FFmpeg. Use the same configuration for acquisition, manifests and official scoring.

```bash
OFFICIAL=/absolute/path/to/local.json
python scripts/download_videos.py --config "$OFFICIAL" --benchmark animweb
python scripts/download_videos.py --config "$OFFICIAL" --benchmark compass
python scripts/acquire_compass_media.py --config "$OFFICIAL" --workers 12
python scripts/prepare_video_manifests.py --config "$OFFICIAL"
```

The downloads use [pinned source revisions](../locks/video-data-sources.json). AnimWeb has 124 tasks. For Compass, acquisition fetches and clips the exact official interval. Cached source URLs and intervals must match before reuse. The full manifest writer retains all 693 official IDs including missing inputs. At evaluation time, 525 were available. A fresh download may have different availability. Exact comparisons require the frozen cohort, the same media hashes and the original missing-input records.

Image manifests come from `download.py` and `prepare.py`. These tools use `data/` beside the scripts. Create `receipts/` for download records. On a shared data mount, link `data/` to the directory configured as `data_root`. See [the data layout](data-catalog-history.md) and [DrawAI](drawai.md). For v1 evaluation, provide an existing combined frozen `cohort.json` with the paths for the deployment. Dataset-specific `manifest.jsonl` files and this combined cohort have different schemas.

## Historical DeepSeek v2 workflow

The original image/video launch tools expect a separate historical NeMo RL Git checkout containing `research/svg_agentic_rl`, its harness v2 modules and its matching Gym checkout. Point the local scorer configuration's `nemo_rl` at that checkout for this workflow. `prepare_run.py` archives the committed revision and creates a new shared output directory.

```bash
python scripts/prepare_run.py --config /absolute/path/to/local.json \
  --harness-config /absolute/path/to/harness.json --launch-config /absolute/path/to/launch.json \
  --kind images --output /shared/eval/high_images --model deepseek-v4.1-flash-1017 \
  --endpoint http://localhost:31541/v1/chat/completions --effort 75
```

Use templates from [configs](../configs), and replace the example endpoint with the reachable model pool URL. Repeat with `--kind videos` in a separate output directory. Preparation sets the data, DINO and FFmpeg paths from the local configuration. It sets the endpoint/model from CLI arguments and the system prompt from the frozen source. Use `--no-thinking` or `--effort 25` for the corresponding older modes.

The original distributed launcher takes the frozen directories through `scripts/run_campaign.py --runs`, plus `--output`, `--endpoint`, `--concurrency`, `--render-concurrency` and `--distributed`. Pass the expected node rank/count in the scheduler environment. Official scoring takes a runs JSON array of `kind`, `run` and `mode` objects. Use `scripts/launch_scores.py` for SOFY, or invoke `scripts/score_worker.py` with the exact run, output, model, benchmark and disjoint rank/world-size assignments. The 3D aggregate worker uses world size one. Collect per-sample aggregates and coverage with `scripts/collect.py --runs FILE --scores DIR --output DIR`.

Recovery overlays use `V2C_RECOVERY_OVERRIDES` to map original infrastructure-error receipts to verified retry receipts with matching input, prompt and sample identities. Fulltrace SFT recovery tools additionally require the original campaign state and accepted qualification artifacts. The deferred SFT controller accepts `--training-python` for both its training and checkpoint-observer processes. Its default is the invoking interpreter.
