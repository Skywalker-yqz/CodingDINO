# DrawAI-Bench Lite

**English** | [简体中文](drawai.zh-CN.md)

The pinned v2.0.0 release has 80 diagrams across four categories. Store the original PNGs and element annotation JSON. The seed-20261110 subset samples 32 of the official IDs. Dataset and scorer revisions are recorded in the [catalog](../catalog.json) and [repo lock](../locks/official-repos.json). See the [official evaluation guide](https://github.com/Renaissance-Mind/DrawAI/blob/75790ed231a0f064cfbbe3e28d0db632234777eb/docs/zh-CN/evaluation.md).

From `research/vision2code_bench`, with the pinned DrawAI checkout in `repos/DrawAI` and the prepared data tree under `data/`:

```bash
mkdir -p receipts
python download.py drawai_bench --workers 12
python prepare.py drawai_bench
uv sync --locked --extra evaluation --no-dev --project repos/DrawAI
repos/DrawAI/.venv/bin/drawai-dataset verify --local-dir data/vision2code/img_to_svg/drawai_bench/raw
```

All models receive the common image-to-SVG prompt and the image. Ground-truth text, boxes and elements stay in private references. Native DINO uses a 448×448 white canvas. Official DrawAI scoring uses Chromium and the dimensions from the annotations. Set `DRAWAI_CHROMIUM_REAL` to the installed browser and `DRAWAI_SVG_RENDERER_BROWSER` to [the wrapper](../scripts/drawai_chromium.sh) when running in a root container.

The campaign computes nine deterministic rules. For independent scoring, export submitted SVGs as `0001.svg` through `0080.svg` as applicable.

```bash
repos/DrawAI/.venv/bin/drawai-evaluate --dataset data/vision2code/img_to_svg/drawai_bench/raw --svg-dir /absolute/path/to/predictions --output-root /absolute/path/to/scores --rule-only
```

The upstream full run adds 30 rubric criteria, requiring its Codex SDK, judge model and credentials. Record the judge configuration and per-metric denominators. The pinned code averages applicable criteria per candidate, then averages candidates and scales by 100. The paper describes Overall as the equal-weight mean of Fidelity and Editability. Report the aggregation actually used. [Paper](https://arxiv.org/abs/2608.00548)
