# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Bounded episode penalty for consecutive identical model tool calls."""

import json
from dataclasses import dataclass, field


@dataclass
class RepeatedToolCalls:
    """Count calls in model order, ignoring call IDs and JSON key ordering.

    Both successful and rejected attempts count. A different name or argument
    resets the streak, while penalties accumulate across streaks in an episode.
    """

    consecutive: int = 0
    maximum_consecutive: int = 0
    penalized_calls: int = 0
    _previous: tuple[str, str] | None = field(default=None, repr=False)

    def record(self, name: str, arguments: str) -> None:
        try:
            normalized = json.dumps(
                json.loads(arguments), sort_keys=True, separators=(",", ":")
            )
        except (ValueError, TypeError):
            normalized = arguments
        signature = (name, normalized)
        self.consecutive = self.consecutive + 1 if signature == self._previous else 1
        self._previous = signature
        self.maximum_consecutive = max(self.maximum_consecutive, self.consecutive)
        if self.consecutive >= 3:
            self.penalized_calls += 1

    @property
    def penalty(self) -> float:
        return min(0.1, round(0.02 * self.penalized_calls, 2))
