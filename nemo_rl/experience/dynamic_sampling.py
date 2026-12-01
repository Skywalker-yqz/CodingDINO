# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""DAPO group filtering for the ungated token-capture rollout stream.

Adapted from upstream fc009e635 / f79dd1546. This branch's GRPO estimator
always excludes invalid rows from its baseline; it has no include-masked
reward policy. Filter on the same FP32 rewards and validity as AdvantageStage.
"""

import asyncio
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nemo_rl.experience.rollout_reassembler import FinalizedGroup


@dataclass
class DynamicSamplingBudget:
    """Count prompt dispatches in one collection window on the controller loop."""

    min_groups: int
    max_attempts: int
    attempts: int = field(init=False, default=0)
    pending: int = field(init=False, default=0)
    skipped_windows: int = field(init=False, default=0)
    room: asyncio.Event = field(init=False, default_factory=asyncio.Event)

    def __post_init__(self) -> None:
        self.room.set()

    @property
    def at_limit(self) -> bool:
        return self.attempts >= self.max_attempts

    def dispatch(self) -> None:
        if self.at_limit:
            raise RuntimeError("Dynamic sampling dispatch exceeded its budget")
        self.attempts += 1
        self.pending += 1
        if self.at_limit:
            self.room.clear()

    def settle(self) -> None:
        self.pending -= 1

    def next_window(self, *, skipped: bool = False) -> None:
        # In-flight attempts remain owned by the rollout pump and were charged
        # when dispatched, including attempts that finish on a later window.
        self.skipped_windows = self.skipped_windows + 1 if skipped else 0
        self.attempts = 0
        self.room.set()


def group_has_no_signal(group: "FinalizedGroup", *, overlong_filtering: bool) -> bool:
    """Whether all valid siblings would receive zero GRPO advantage."""
    count = group.total_row_count
    columns = (
        group.reward_original,
        group.reward_for_training,
        group.reward_mask_sample,
        group.reward_truncated,
    )
    if count <= 0 or any(len(column) != count for column in columns):
        raise ValueError("Dynamic sampling requires aligned finalized reward columns")
    if group.loss_multiplier not in (0.0, 1.0):
        raise ValueError("Dynamic sampling requires a binary dataset loss weight")
    if not all(math.isfinite(value) for value in group.reward_original):
        raise ValueError("Dynamic sampling requires finite native rewards")
    voters = [
        reward
        for reward, masked, truncated in zip(
            group.reward_for_training,
            group.reward_mask_sample,
            group.reward_truncated,
            strict=True,
        )
        if group.loss_multiplier > 0
        and not masked
        and not (overlong_filtering and truncated)
    ]
    if not all(math.isfinite(value) for value in voters):
        raise ValueError("Dynamic sampling requires finite voting rewards")
    return len(voters) <= 1 or max(voters) == min(voters)


@dataclass
class StreamingDynamicSampling:
    """Filter decisions plus interval statistics over *all* finalized groups.

    The rollout stream is not stamped to learner steps. These are completions
    since the previous metrics drain, not rewards of a specific policy version.
    Counters are diagnostic only and may reset on a controller restart.
    """

    overlong_filtering: bool
    groups: int = 0
    dropped: int = 0
    reward_sum: float = 0.0
    samples: int = 0

    def discard(self, group: "FinalizedGroup") -> bool:
        dropped = group_has_no_signal(group, overlong_filtering=self.overlong_filtering)
        self.groups += 1
        self.dropped += int(dropped)
        self.reward_sum += sum(group.reward_original)
        self.samples += len(group.reward_original)
        return dropped

    def drain_metrics(self) -> dict[str, float]:
        metrics = {
            "dynamic_sampling/completed_groups": float(self.groups),
            "dynamic_sampling/zero_variance_groups": float(self.dropped),
            "dynamic_sampling/completed_samples": float(self.samples),
        }
        if self.groups:
            metrics["dynamic_sampling/zero_variance_fraction"] = (
                self.dropped / self.groups
            )
        if self.samples:
            metrics["dynamic_sampling/unfiltered_reward"] = (
                self.reward_sum / self.samples
            )
        self.groups = self.dropped = self.samples = 0
        self.reward_sum = 0.0
        return metrics
