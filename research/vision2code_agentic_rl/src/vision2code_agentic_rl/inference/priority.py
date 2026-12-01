# SPDX-License-Identifier: Apache-2.0
"""Pause training model calls at safe boundaries while validation owns the fleet."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from time import monotonic


class EvaluationPriorityGate:
    """Drain admitted training calls, then hold later calls without changing history."""

    def __init__(self) -> None:
        self._condition = asyncio.Condition()
        self.enabled = False
        self.active_training = 0
        self.active_validation = 0
        self.waiting_training = 0
        self.training_wait_seconds = 0.0

    def snapshot(self) -> dict[str, bool | int | float]:
        """Return observed admission state, including blocked training requests."""
        return dict(
            enabled=self.enabled,
            active_training=self.active_training,
            active_validation=self.active_validation,
            waiting_training=self.waiting_training,
            training_wait_seconds=self.training_wait_seconds,
        )

    async def set_priority(
        self, enabled: bool, *, drain_timeout_s: float = 900
    ) -> dict[str, bool | int | float]:
        """Stop new training admissions and await existing calls when enabling."""
        async with self._condition:
            self.enabled = enabled
            self._condition.notify_all()
            if enabled:
                await asyncio.wait_for(
                    self._condition.wait_for(lambda: self.active_training == 0),
                    timeout=drain_timeout_s,
                )
            return self.snapshot()

    @asynccontextmanager
    async def admit(self, *, validation: bool) -> AsyncIterator[None]:
        """Let validation bypass held training calls; release counters on failure."""
        async with self._condition:
            if not validation:
                started = monotonic()
                self.waiting_training += 1
                try:
                    await self._condition.wait_for(lambda: not self.enabled)
                finally:
                    self.waiting_training -= 1
                    self.training_wait_seconds += monotonic() - started
                self.active_training += 1
            else:
                self.active_validation += 1
        try:
            yield
        finally:
            async with self._condition:
                if validation:
                    self.active_validation -= 1
                else:
                    self.active_training -= 1
                self._condition.notify_all()
