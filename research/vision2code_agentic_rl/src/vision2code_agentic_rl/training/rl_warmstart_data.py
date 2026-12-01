# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Restore an audited sampling cursor independently of model-only warm starts."""

import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from vision2code_agentic_rl.training.rl_warmstart import BestWarmStart, atomic


def restore_warm_start_data(
    actor_args: Any, warm: BestWarmStart, configuration: dict, run: Path
) -> None:
    settings = configuration["vision2code_rl"]
    location = settings.get("best_warm_start_data_manifest")
    if location is None:
        return
    manifest_path = Path(location)
    if (
        hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        != settings["best_warm_start_data_manifest_sha256"]
    ):
        raise ValueError("Warm-start data manifest changed")
    manifest = json.loads(manifest_path.read_text())
    dataset = Path(configuration["data"]["train"]["data_path"])
    if (
        manifest["schema"] != "vision2code.best_warm_data.v1"
        or manifest["source_step"] != warm.source_step
        or manifest["source_campaign"] != warm.source_campaign
        or manifest["source_task_id"] != warm.source_task_id
        or manifest["data_path"] != str(dataset)
        or hashlib.sha256(dataset.read_bytes()).hexdigest() != manifest["data_sha256"]
    ):
        raise ValueError("Warm-start data boundary differs from the pinned model")
    skipped = manifest["skipped_sample_ids"]
    if (
        len(skipped) != len(set(skipped))
        or len(skipped) != manifest["skipped_count"]
        or not set(manifest["observed_prior_sample_ids"]) <= set(skipped)
        or manifest["next_planned_steps_overlap_with_skipped"] != 0
        or manifest["resumed_loader_order_verified"] is not True
    ):
        raise ValueError("Warm-start exclusion identities are inconsistent")
    payload = Path(manifest["state_path"])
    if hashlib.sha256(payload.read_bytes()).hexdigest() != manifest["state_sha256"]:
        raise ValueError("Warm-start dataloader payload changed")
    state = torch.load(payload, map_location="cpu", weights_only=False)
    cursor = manifest["skipped_count"]
    batch_size = configuration["grpo"]["num_prompts_per_step"]
    if (
        cursor % batch_size
        or cursor < warm.source_step * batch_size
        or state["_sampler_iter_state"]["samples_yielded"] != cursor
        or state["_sampler_iter_state"]["sampler_iter_state"]["yielded"] != cursor
        or state["_sampler_iter_yielded"] != cursor // batch_size
        or state["_num_yielded"] != cursor // batch_size
        or manifest["remaining_count"]
        < (configuration["grpo"]["max_num_steps"] - warm.training_start_step) * batch_size
    ):
        raise ValueError("Warm-start sampler cursor or remaining capacity is invalid")
    actor_args.dataloader.load_state_dict(state)
    receipt_path = run / "best_warm_start_input.json"
    receipt = json.loads(receipt_path.read_text())
    if (
        receipt["source_step"] != warm.source_step
        or receipt["optimizer_reset"] is not True
    ):
        raise ValueError(
            "Data continuation requires the matching fresh-optimizer receipt"
        )
    receipt.update(
        dataloader_reset=False,
        dataloader_restored=True,
        data_continuation_manifest=str(manifest_path),
        data_continuation_manifest_sha256=settings[
            "best_warm_start_data_manifest_sha256"
        ],
        skipped_prompt_count=cursor,
        remaining_prompt_count=manifest["remaining_count"],
        conservative_prefetch_skip_count=cursor - warm.source_step * batch_size,
    )
    atomic(receipt_path, receipt)
