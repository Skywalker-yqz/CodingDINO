# SPDX-License-Identifier: Apache-2.0
"""Matched-frame DINOv2-large episode scoring for Vision2Code Harness v1."""

import io
import json
import math
from pathlib import Path

from PIL import Image

from .images import rgb_on_white
from vision2code.core.types import Blob, Result, Task


class InvalidSubmission(ValueError):
    """Generated render is incomplete or does not match the submitted source."""


def load_scorer(model_path: Path, preprocessor_path: Path, device: str):
    from vision2code_agentic_rl.rewards.encoders import DinoScorer

    config = json.loads((model_path / "config.json").read_text())
    if (
        config["model_type"] != "dinov2"
        or config["hidden_size"] != 1024
        or config["num_hidden_layers"] != 24
    ):
        raise ValueError(
            "DINOv2-large (hidden_size=1024, layers=24) is required for base visual scoring"
        )
    return DinoScorer(model_path, device, preprocessor_path)


def score_episode(episode, store, scorer):
    if not episode["submitted_ref"]:
        for name in ("last_execute", "last_render"):
            if episode.get(name):
                evidence = store.json(Blob.model_validate(episode[name]), Result)
                if evidence.status == "unknown":
                    execution_ref = evidence.extensions.get("execution_ref")
                    if name == "last_render" and execution_ref:
                        execution = store.json(
                            Blob.model_validate(execution_ref), Result
                        )
                        if execution.status == "failed":
                            continue
                    return dict(
                        status="infrastructure_error",
                        dino=None,
                        reward=None,
                        frame_scores=[],
                        execution_success=False,
                        diagnostics=[
                            d.model_dump(mode="json") for d in evidence.diagnostics
                        ],
                    )
        return dict(
            status="not_submitted",
            dino=None,
            reward=0.0,
            frame_scores=[],
            execution_success=False,
        )
    task = store.json(Blob.model_validate(episode["task_ref"]), Task)
    rendered = store.json(Blob.model_validate(episode["last_render"]), Result)
    if (
        rendered.status != "ok"
        or rendered.artifact_ref.model_dump() != episode["submitted_ref"]
    ):
        raise InvalidSubmission("Final render does not belong to submitted source")
    references = {im.observation_id: im for im in task.images if im.role == "target"}
    candidates = {im.observation_id: im for im in rendered.images}
    if references.keys() != candidates.keys() or len(candidates) != len(
        rendered.images
    ):
        raise InvalidSubmission("Final render must cover the complete fixed timeline")
    pairs = []
    for ident, reference in references.items():
        pair = []
        for im in (reference, candidates[ident]):
            with Image.open(io.BytesIO(store.read(im.blob))) as opened:
                pair.append(rgb_on_white(opened))
        pairs.append(tuple(pair))
    scores = scorer.similarities(pairs)
    if len(scores) != len(pairs) or not all(math.isfinite(s) for s in scores):
        raise ValueError("Incomplete/nonfinite DINO measurement")
    mean = sum(scores) / len(scores)
    observations = {o.id: o for o in task.observations}
    sampling = (
        store.json(task.video.decode_manifest_ref) if task.video is not None else {}
    )
    return dict(
        status="scored",
        dino=mean,
        reward=mean,
        execution_success=True,
        pixel_alpha_policy="composite_on_white",
        sampling_fps=sampling.get("sampling_fps"),
        duration_seconds=task.video.duration_seconds if task.video else None,
        reward_reduction="mean matched-frame DINO CLS cosine; equal weight per sample",
        frame_scores=[
            dict(
                observation_id=k,
                time_seconds=observations[k].time_seconds,
                dino=s,
                reward=s,
            )
            for k, s in zip(references, scores, strict=True)
        ],
    )
