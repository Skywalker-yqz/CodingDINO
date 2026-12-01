# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit-finish multi-encoder rewards with parallel batched GPU RPCs."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from typing import Literal

from PIL import Image

from vision2code_agentic_rl.harness.vision2code_harness_v1.scoring import (
    InvalidSubmission,
    score_episode,
)
from vision2code_agentic_rl.rewards.dino import DinoServiceConfig, RemoteDinoScorer
from vision2code_agentic_rl.training.rl_reward_config import VisionRewardConfig

# isort: split
from vision2code.core.store import Store
from vision2code.core.types import Blob, Task


class Dino448Scorer:
    """Resize complete frames to 448x448 before bounded batched GPU RPCs."""

    def __init__(self, remote: RemoteDinoScorer, *, metric: Literal["dino", "depth"] = "dino"):
        self.remote = remote
        self.metric = metric

    def similarities(self, pairs: list[tuple[Image.Image, Image.Image]]) -> list[float]:
        resized = [
            tuple(image.resize((448, 448), Image.Resampling.BICUBIC) for image in pair)
            for pair in pairs
        ]
        if self.metric == "depth":
            return self.remote.depth_similarities(resized)
        return self.remote.similarities(resized)


def validate_reward_config(
    config: DinoServiceConfig, reward: VisionRewardConfig
) -> None:
    """Reject mismatched encoder architectures or cropping preprocessors before rollout."""
    model = json.loads((config.dino_model / "config.json").read_text())
    preprocessing = json.loads(config.dino_preprocessor.read_text())
    if (
        model["model_type"] != "dinov2"
        or model["hidden_size"] != 1024
        or model["num_hidden_layers"] != 24
    ):
        raise ValueError("Vision2Code RL requires DINOv2-large")
    if (
        preprocessing["size"] != {"height": 448, "width": 448}
        or preprocessing["do_center_crop"]
    ):
        raise ValueError("Vision2Code RL requires full-frame resize to 448x448")
    if reward.encoder != "dinov2_l":
        secondary_model = reward.require_dinov3_model()
        secondary = json.loads((secondary_model / "config.json").read_text())
        if (
            secondary["model_type"] != "dinov3_vit"
            or secondary["hidden_size"] != 1024
            or secondary["num_hidden_layers"] != 24
            or secondary["patch_size"] != 16
        ):
            raise ValueError("Vision2Code DINOv3 rewards require DINOv3-ViT-L/16")
        v2_ranks = config.dino_ranks[0::2]
        v3_ranks = config.dino_ranks[1::2]
        if (
            len(config.dino_ranks) < 2
            or len(config.dino_ranks) % 2 != 0
            or config.rank_models is None
            or any(config.model_for_rank(r).resolve() != config.dino_model.resolve() for r in v2_ranks)
            or any(config.model_for_rank(r).resolve() != secondary_model.resolve() for r in v3_ranks)
        ):
            raise ValueError(
                "Encoder rewards require even-indexed ranks=DINOv2-L and odd-indexed ranks=DINOv3-L"
            )
    elif config.rank_models is not None:
        raise ValueError(
            "The homogeneous DINOv2-L reward must not override scoring ranks"
        )
    if config.depth != reward.depth:
        raise ValueError("Reward and GPU service depth configurations differ")
    if reward.depth is not None:
        depth_model = json.loads((reward.depth.model / "config.json").read_text())
        depth_processor = json.loads(
            (reward.depth.model / "preprocessor_config.json").read_text()
        )
        if (
            depth_model["model_type"] != "depth_anything"
            or depth_processor["image_processor_type"] != "DPTImageProcessor"
        ):
            raise ValueError(
                "Depth reward requires a local Depth Anything model and pinned DPT processor"
            )
        if not list(reward.depth.model.glob("*.safetensors")):
            raise ValueError("Depth model has no local safetensors weights")


def episode_reward(episode: dict, scorer: Dino448Scorer) -> dict:
    """Score one valid submitted source; policy failures receive zero reward."""
    invalid = dict(
        status="not_submitted",
        reward=0.0,
        dino=None,
        execution_success=False,
        frame_scores=[],
    )
    if (
        episode.get("failure")
        or episode.get("submission_mode") != "agent_finish"
        or not episode.get("submitted_ref")
        or not episode.get("last_render")
    ):
        return invalid
    try:
        return score_episode(episode, Store(Path(episode["store"])), scorer)
    except InvalidSubmission as error:
        return dict(invalid, status="invalid_submission", error=str(error))


def remote_episode_reward(
    episode: dict, config: DinoServiceConfig, reward: VisionRewardConfig
) -> dict:
    """Score submitted outputs concurrently across learner-side DINOv2, DINOv3, and Depth sidecars."""
    if reward.encoder == "dinov2_l":
        return episode_reward(episode, Dino448Scorer(RemoteDinoScorer(config)))

    v2_ranks = config.dino_ranks[0::2]
    v3_ranks = config.dino_ranks[1::2]
    primary_config = config.model_copy(
        update={
            "dino_ranks": v2_ranks,
            "rank_models": {r: config.model_for_rank(r) for r in v2_ranks},
        }
    )
    secondary_config = config.model_copy(
        update={
            "dino_ranks": v3_ranks,
            "rank_models": {r: config.model_for_rank(r) for r in v3_ranks},
        }
    )

    # Check upfront whether depth applies to this episode so all encoders can execute in parallel.
    task_type: str | None = None
    apply_depth = False
    if reward.encoder == "mixed_depth_3d":
        if (
            not episode.get("failure")
            and episode.get("submission_mode") == "agent_finish"
            and episode.get("submitted_ref")
            and episode.get("last_render")
        ):
            store = Store(Path(episode["store"]))
            task = store.json(Blob.model_validate(episode["task_ref"]), Task)
            task_type = task.task_type
            apply_depth = (
                True
                if reward.depth_scope == "all"
                else task_type in {"threejs", "blender"}
            )

    with ThreadPoolExecutor(max_workers=3 if apply_depth else 2) as pool:
        fut_v2 = pool.submit(
            episode_reward, episode, Dino448Scorer(RemoteDinoScorer(primary_config))
        )
        fut_v3 = pool.submit(
            episode_reward, episode, Dino448Scorer(RemoteDinoScorer(secondary_config))
        )
        fut_depth = (
            pool.submit(
                episode_reward,
                episode,
                Dino448Scorer(RemoteDinoScorer(config), metric="depth"),
            )
            if apply_depth
            else None
        )
        primary = fut_v2.result()
        primary.update(dinov3=None, reward_encoder=reward.encoder)
        if reward.encoder == "mixed_depth_3d":
            primary.update(depth=None, depth_applied=False, reward_task_type=None)
        if primary["status"] != "scored":
            return primary
        secondary = fut_v3.result()
        measured_depth = fut_depth.result() if fut_depth is not None else None

    if secondary["status"] != "scored":
        raise RuntimeError("The immutable render changed between encoder measurements")
    for frame, other in zip(
        primary["frame_scores"], secondary["frame_scores"], strict=True
    ):
        if (frame["observation_id"], frame["time_seconds"]) != (
            other["observation_id"],
            other["time_seconds"],
        ):
            raise ValueError(
                "DINO encoder measurements must use identical frame timestamps"
            )
        frame["dinov3"] = other["dino"]
        frame["reward"] = (
            other["dino"]
            if reward.encoder == "dinov3_l"
            else (frame["dino"] + other["dino"]) / 2
        )
    primary["dinov3"] = secondary["dino"]
    primary["reward"] = sum(frame["reward"] for frame in primary["frame_scores"]) / len(
        primary["frame_scores"]
    )
    primary["reward_reduction"] = (
        "mean matched-frame DINOv3-L CLS cosine; common dino field is DINOv2-L"
        if reward.encoder == "dinov3_l"
        else "mean matched-frame (0.5 DINOv2-L + 0.5 DINOv3-L) CLS cosine; common dino field is DINOv2-L"
    )

    if reward.encoder == "mixed_depth_3d":
        if task_type is None:
            store = Store(Path(episode["store"]))
            task_type = store.json(Blob.model_validate(episode["task_ref"]), Task).task_type
        primary["reward_task_type"] = task_type
        primary["depth_applied"] = apply_depth
        primary["reward_weights"] = dict(dinov2=0.5, dinov3=0.5, depth=0.0)
        if apply_depth:
            assert measured_depth is not None
            if measured_depth["status"] != "scored":
                raise RuntimeError(
                    "The immutable render changed before depth measurement"
                )
            for frame, depth_frame in zip(
                primary["frame_scores"], measured_depth["frame_scores"], strict=True
            ):
                if (frame["observation_id"], frame["time_seconds"]) != (
                    depth_frame["observation_id"],
                    depth_frame["time_seconds"],
                ):
                    raise ValueError(
                        "Depth and DINO measurements must use identical frame timestamps"
                    )
                if not 0 <= depth_frame["dino"] <= 1:
                    raise ValueError("Depth agreement must lie in [0,1]")
                frame["depth"] = depth_frame["dino"]
                frame["reward"] = (
                    frame["dino"] + frame["dinov3"] + frame["depth"]
                ) / 3
            primary["depth"] = measured_depth["dino"]
            primary["reward_weights"] = dict(dinov2=1 / 3, dinov3=1 / 3, depth=1 / 3)
            primary["reward"] = sum(
                f["reward"] for f in primary["frame_scores"]
            ) / len(primary["frame_scores"])
        primary["reward_reduction"] = (
            "mean over all matched frames: threejs/blender (DINOv2-L+DINOv3-L+depth)/3; "
            "other task types (DINOv2-L+DINOv3-L)/2; full448 white RGB canvas; "
            "depth is median/mean-absolute-deviation normalized agreement"
        )
    return primary
