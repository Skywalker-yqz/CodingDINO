# SPDX-License-Identifier: Apache-2.0
"""Capacity admission across independent native rollout pools."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PendingRollout:
    prompt: dict[str, Any]
    target_step: int | None
    group_id: str
    benchmark: str
    required_slots: int
    queued_at: float


class RolloutLease:
    def __init__(self, slots: int, release: Callable[[int], None]) -> None:
        self._remaining = slots
        self._release = release
        self._sealed: set[int] = set()

    def seal_sibling(self, generation_index: int) -> None:
        if generation_index in self._sealed:
            return
        if self._remaining == 0:
            raise RuntimeError("Sealed more siblings than the rollout lease owns")
        self._sealed.add(generation_index)
        self._remaining -= 1
        self._release(1)

    def close(self) -> None:
        if self._remaining:
            self._release(self._remaining)
            self._remaining = 0


class RolloutAdmission:
    def __init__(self, slots: dict[str, int]) -> None:
        if not slots or any(type(n) is not int or n < 1 for n in slots.values()):
            raise ValueError("Each configured rollout pool needs positive capacity")
        self.capacity = slots.copy()
        self.available = slots.copy()
        self.changed = asyncio.Event()

    async def take(
        self, pending: list[PendingRollout]
    ) -> tuple[PendingRollout, RolloutLease]:
        """Preserve order within a suite while dispatching any suite with room."""
        if not pending:
            raise ValueError("Cannot dispatch an empty rollout queue")
        while True:
            self.changed.clear()
            seen = set()
            for index, request in enumerate(pending):
                benchmark, slots = request.benchmark, request.required_slots
                if (
                    benchmark not in self.capacity
                    or not 0 <= slots <= self.capacity[benchmark]
                ):
                    raise ValueError("Rollout does not fit a configured benchmark pool")
                if benchmark in seen:
                    continue
                seen.add(benchmark)
                if slots <= self.available[benchmark]:
                    self.available[benchmark] -= slots
                    pending.pop(index)
                    return request, RolloutLease(
                        slots, lambda count: self.release(benchmark, count)
                    )
            await self.changed.wait()

    def release(self, benchmark: str, slots: int) -> None:
        headroom = self.available[benchmark] + slots
        if headroom > self.capacity[benchmark]:
            raise RuntimeError("Released more rollout capacity than was acquired")
        self.available[benchmark] = headroom
        self.changed.set()
