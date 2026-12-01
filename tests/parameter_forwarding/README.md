# Path and launcher regression tests

**English** · [简体中文](README.zh-CN.md)

Run this CPU-only suite after changing a launcher, deployment profile, campaign writer or runtime path. It uses temporary directories with spaces in their names, creates synthetic inputs and starts the public entry points from a separate working directory. The assertions inspect the files and arguments that downstream consumers actually receive.

From the repository root in a Linux environment with Bash, Git and Python 3.12, activate your Python environment so its `python3` is on PATH. Install FFmpeg and FFprobe on PATH to include the two-frame video decoding check. The probes use PyYAML, Pydantic 2, Pillow, NumPy, Jinja2 and aiohttp.

```bash
PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover -s tests/parameter_forwarding -v
```

| Path through the repository | Observation point |
| --- | --- |
| `v2c` → Python / uv | Interpreter arguments, child working directory, temporary/cache directories and imports |
| RL prepare → train | Campaign files for all 13 presets, head and worker startup arguments, actor registry and driver configuration |
| Harness inference | Task records, prompt/config paths and endpoint request for single and batch inputs |
| Evaluation prepare → generate → score → collect | Frozen dependencies, worker commands, HF and native GDN configurations, official scorer inputs and Compass coverage |
| H800 and PPU SFT | Dataset preparation, model and tokenizer paths, learner/worker registration and deployment settings |
| Historical evaluation utilities | External launch/harness profiles, scorer environment, controller and observer interpreter |

Model inference, GPU training, rendering, distributed services and numerical metric implementations are represented by test doubles at their process or API boundaries. The frozen evaluation fixture exercises 693 Compass entries, including 525 with inputs. Tests create synthetic receipts and discard them along with temporary campaigns.
