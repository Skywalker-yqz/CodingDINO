# SPDX-License-Identifier: Apache-2.0
"""Streaming per-node GPU scorer computing both DINOv2-Large and DINOv3-Large native metrics."""

from __future__ import annotations

import argparse
import io
import json
import math
import time
from pathlib import Path

from PIL import Image

from vision2code.core.store import Store, atomic, canonical
from vision2code.core.types import Blob, Result, Task
from vision2code_agentic_rl.harness.vision2code_harness_v1.images import rgb_on_white
from vision2code_agentic_rl.harness.vision2code_harness_v1.scoring import (
    load_scorer,
    score_episode,
)
from vision2code_agentic_rl.rewards.encoders import DinoScorer


def _score_dinov3_pairs(episode: dict, store: Store, dinov3: DinoScorer | None) -> float | None:
    if dinov3 is None or not episode.get("submitted_ref"):
        return None
    task = store.json(Blob.model_validate(episode["task_ref"]), Task)
    rendered = store.json(Blob.model_validate(episode["last_render"]), Result)
    references = {im.observation_id: im for im in task.images if im.role == "target"}
    candidates = {im.observation_id: im for im in rendered.images}
    pairs = []
    for ident, reference in references.items():
        pair = []
        for im in (reference, candidates[ident]):
            with Image.open(io.BytesIO(store.read(im.blob))) as opened:
                pair.append(rgb_on_white(opened))
        pairs.append(tuple(pair))
    vals = dinov3.similarities(pairs)
    if len(vals) != len(pairs) or not all(math.isfinite(v) for v in vals):
        return None
    return sum(vals) / len(vals)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue-file", type=Path, required=True)
    parser.add_argument("--done-marker", type=Path, required=True)
    parser.add_argument("--dino-model", type=Path, required=True)
    parser.add_argument("--dino-preprocessor", type=Path, required=True)
    parser.add_argument("--dinov3-model", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--summary-out", type=Path, required=True)
    args = parser.parse_args()

    started = time.time()
    import torch

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    scorer = load_scorer(args.dino_model, args.dino_preprocessor, args.device)
    dinov3 = (
        DinoScorer(args.dinov3_model, args.device, args.dino_preprocessor)
        if args.dinov3_model is not None and args.dinov3_model.is_dir()
        else None
    )
    loaded = time.time()

    processed_lines = 0
    scored_count = 0
    while True:
        lines: list[str] = []
        if args.queue_file.is_file():
            lines = [
                ln
                for ln in args.queue_file.read_text().splitlines()
                if ln.strip()
            ]
        batch = lines[processed_lines:]
        for raw in batch:
            item = json.loads(raw)
            receipt_path = Path(item["receipt"])
            if not receipt_path.is_file():
                continue
            row = json.loads(receipt_path.read_text())
            if row["score"]["status"] == "pending_scoring":
                try:
                    store = Store(receipt_path.parent / "store")
                    score = score_episode(row["episode"], store, scorer)
                    if score["status"] == "scored":
                        d3 = _score_dinov3_pairs(row["episode"], store, dinov3)
                        if d3 is not None:
                            score["dinov3"] = d3
                            score["mixed_dino_50_50"] = 0.5 * (score["dino"] + d3)
                    row["score"] = score
                except Exception as exc:
                    row["score"] = {
                        "status": "infrastructure_error",
                        "dino": None,
                        "reward": None,
                        "error": str(exc),
                        "execution_success": False,
                    }
                atomic(receipt_path, canonical(row))
            scored_count += 1
            processed_lines += 1

        if args.done_marker.is_file() and processed_lines >= len(lines):
            break
        if not batch:
            time.sleep(0.25)

    atomic(
        args.summary_out,
        canonical(
            {
                "started_unix": started,
                "model_loaded_unix": loaded,
                "finished_unix": time.time(),
                "scored_receipts": scored_count,
                "dinov3_enabled": dinov3 is not None,
                "device": args.device,
            }
        ),
    )


if __name__ == "__main__":
    main()
