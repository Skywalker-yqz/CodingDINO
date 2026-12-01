from paths import REPOS
"""LaTCoder official metric functions, with explicit paths, optional HTTP asset cache, and no hard-coded GPU/proxy."""

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path


def _install_asset_cache(cache_manifest: Path):
    cache = json.loads(cache_manifest.read_text())
    content = {}
    for url, item in cache.get("assets", {}).items():
        raw = Path(item["path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == item["sha256"]
        content[url] = (item, raw)
    if not content:
        return
    from playwright.sync_api import Browser, Page

    original_context = Browser.new_context
    original_screenshot = Page.screenshot

    def context(browser, *a, **kw):
        result = original_context(browser, *a, **kw)

        def route(item):
            url = item.request.url
            if url in content:
                record, body = content[url]
                item.fulfill(status=record["status"], headers=record["headers"], body=body)
            else:
                item.continue_()

        result.route("**/*", route)
        return result

    def screenshot(page, *a, **kw):
        try:
            page.wait_for_function('document.fonts.status === "loaded"', timeout=15000)
            page.evaluate(
                "() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))"
            )
        except Exception:
            pass
        return original_screenshot(page, *a, **kw)

    Browser.new_context = context
    Page.screenshot = screenshot


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world-size", type=int, default=1)
    p.add_argument("--clip-checkpoint", type=Path, required=True)
    p.add_argument("--asset-cache", type=Path, default=None)
    a = p.parse_args()

    if a.asset_cache is not None and a.asset_cache.is_file():
        _install_asset_cache(a.asset_cache)

    root = REPOS / "naturalcc/examples/latcoder"
    sys.path.insert(0, str(root))
    from evaluation import metrics
    from evaluation.design2code import visual_score as visual_module
    from evaluation.design2code.visual_score import visual_score_v3
    from evaluation.mrweb.study import mae_score
    import clip
    import numpy as np
    import torch
    from PIL import Image

    metrics.CLIP_MODEL, metrics.CLIP_PREPROCESS = clip.load(
        str(a.clip_checkpoint), device=a.device
    )
    visual_module.CLIP_MODEL, visual_module.CLIP_PREPROCESS = (
        metrics.CLIP_MODEL,
        metrics.CLIP_PREPROCESS,
    )
    torch.manual_seed(1037)
    np.random.seed(1037)
    random.seed(1037)

    refs = {r["id"]: r for r in map(json.loads, a.manifest.read_text().splitlines())}
    rows = [r for r in json.loads(a.index.read_text()) if r["benchmark"] == "cc_hard"]
    rows = rows[: a.limit] if a.limit else rows
    rows = rows[a.rank :: a.world_size]
    a.output.mkdir(parents=True, exist_ok=True)
    scores = []
    previous = {}
    if (a.output / "per_sample.jsonl").exists():
        for line in (a.output / "per_sample.jsonl").read_text().splitlines():
            try:
                item = json.loads(line)
                previous[item["sample_id"]] = item
            except ValueError:
                pass

    with (a.output / "per_sample.jsonl").open("w") as log:
        for r in rows:
            if previous.get(r["sample_id"], {}).get("status") == "scored":
                result = previous[r["sample_id"]]
                scores.append(result)
                log.write(json.dumps(result) + "\n")
                log.flush()
                continue
            result = dict(
                sample_id=r["sample_id"], status=r["status"], rendered=bool(r["submitted"])
            )
            if r["submitted"]:
                try:
                    ref_html = (
                        a.data_root
                        / refs[r["original_id"]]["private_references"]["reference.html"]
                    )
                    pred = Path(r["source"])
                    gt = Path(r["input_path"])
                    render = Path(r["rendered_images"][0]["path"])
                    tree_bleu, tree_rouge = metrics.dom_sim(
                        ref_html.read_text(), pred.read_text()
                    )
                    from html2shot_sync import html2shot

                    paired = a.output / "paired_renders" / r["original_id"]
                    paired.mkdir(parents=True, exist_ok=True)
                    gt = paired / "reference.png"
                    render = paired / "prediction.png"
                    html2shot(ref_html.read_text(), gt)
                    html2shot(pred.read_text(), render)
                    with Image.open(gt) as image:
                        ref_image = image.convert("RGB")
                    with Image.open(render) as image:
                        gen_image = image.convert("RGB")
                    clip_val = metrics.clip_sim(gen_image, ref_image, a.device)
                    mae = float(mae_score(ref_image, gen_image))
                    tmp = a.output / "visual_blocks" / r["original_id"]
                    tmp.mkdir(parents=True, exist_ok=True)
                    (
                        area,
                        visual,
                        block,
                        text,
                        position,
                        color,
                        visual_clip,
                    ) = visual_score_v3(
                        str(ref_html),
                        str(pred),
                        str(gt),
                        str(render),
                        str(tmp),
                        device=a.device,
                    )
                    result.update(
                        status="scored",
                        tree_bleu=tree_bleu,
                        tree_rouge=tree_rouge,
                        clip=clip_val,
                        mae=mae,
                        visual_score=visual,
                        block=block,
                        text=text,
                        position=position,
                        color=color,
                        visual_clip=visual_clip,
                    )
                    if any(
                        not math.isfinite(result[k])
                        for k in (
                            "tree_bleu",
                            "tree_rouge",
                            "clip",
                            "mae",
                            "visual_score",
                            "block",
                            "text",
                            "position",
                            "color",
                            "visual_clip",
                        )
                    ):
                        raise ValueError("Nonfinite metric")
                except Exception as exc:
                    import traceback

                    traceback.print_exc()
                    result.update(status="scorer_error", error=str(exc))
            scores.append(result)
            log.write(json.dumps(result, allow_nan=False) + "\n")
            log.flush()
            print(result["sample_id"], result["status"], flush=True)

    valid = [r for r in scores if r["status"] == "scored"]
    summary = dict(
        attempted=len(scores),
        rendered=sum(r["rendered"] for r in scores),
        scored=len(valid),
        scorer_errors=sum(r["status"] == "scorer_error" for r in scores),
    )
    for key in (
        "tree_bleu",
        "tree_rouge",
        "clip",
        "mae",
        "visual_score",
        "block",
        "text",
        "position",
        "color",
        "visual_clip",
    ):
        summary[key] = sum(r[key] for r in valid) / len(valid) if valid else None
    (a.output / "summary.json").write_text(
        json.dumps(
            dict(
                scores=summary,
                validation_only=bool(a.limit),
                method="Official LaTCoder dom_sim(ref,pred), CLIP-B/32, visual_score_v3, MAE process_imgs max512. TreeBLEU matches candidate subtree precision; TreeROUGE distinct-reference-subtree recall. Both immutable submitted HTML and reference HTML rendered with the same official browser/fonts/viewport; official visual scorer recolors HTML for block extraction. Seeds1037.",
            ),
            indent=2,
        )
        + "\n"
    )
    if summary["scorer_errors"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
