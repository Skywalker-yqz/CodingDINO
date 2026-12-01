# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Initial validation completes after refit and before any controller pump."""

import asyncio
from collections.abc import Coroutine
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from nemo_rl.algorithms.grpo import GRPOConfig
from nemo_rl.algorithms.single_controller import SingleControllerActor


class PumpsStarted(Exception):
    pass


@pytest.mark.parametrize(
    "enabled,steps,stale",
    [(True, 0, True), (True, 0, False), (False, 0, True), (True, 5, True)],
)
def test_initial_validation_order_and_resume_gating(
    monkeypatch: pytest.MonkeyPatch, enabled: bool, steps: int, stale: bool
) -> None:
    events = []
    actor = object.__new__(SingleControllerActor.__ray_metadata__.modified_class)
    actor._algo_cfg = GRPOConfig(val_at_start=enabled)
    actor._train_steps = steps
    actor._trainer_version = steps
    actor._weight_synchronizer = SimpleNamespace(is_stale=stale)

    async def sync() -> None:
        events.append("refit")

    actor._sync_weights = AsyncMock(side_effect=sync)
    actor._rollout_manager = SimpleNamespace(
        set_weight_version=lambda version: events.append(("version", version))
    )
    actor._step_validation_callback = lambda *args: events.append(
        ("validation", args[-2], args[-1])
    )
    actor._gen = object()
    actor._env_handles = {}
    actor._logger = Mock()
    actor._maybe_restore_replay_buffer = AsyncMock(return_value=0)
    actor._maybe_restore_rollout_recovery = AsyncMock()
    actor._maybe_restore_replacement_reserve = AsyncMock()
    actor._validate_restored_sampler_cursor = Mock()
    actor._log_rollout_restore_metrics = Mock()
    actor._rollout_pump = AsyncMock()

    def start_pump(coro: Coroutine[Any, Any, Any]) -> None:
        coro.close()
        events.append("pump")
        raise PumpsStarted

    monkeypatch.setattr(asyncio, "create_task", start_pump)
    with pytest.raises(PumpsStarted):
        asyncio.run(actor._run_pumps())
    expected = (["refit"] if stale else []) + [("version", steps)]
    if enabled and steps == 0:
        expected.append(("validation", 0, False))
    assert events == expected + ["pump"]
    assert actor._sync_weights.await_count == int(stale)


def test_initial_validation_failure_prevents_every_pump(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    actor = object.__new__(SingleControllerActor.__ray_metadata__.modified_class)
    actor._algo_cfg = GRPOConfig(val_at_start=True)
    actor._train_steps = actor._trainer_version = 0
    actor._weight_synchronizer = SimpleNamespace(is_stale=True)
    actor._sync_weights = AsyncMock()
    actor._rollout_manager = SimpleNamespace(set_weight_version=Mock())
    actor._gen = object()
    actor._env_handles = {}
    actor._logger = Mock()
    actor._step_validation_callback = Mock(
        side_effect=ValueError("initial audit failed")
    )
    start_pump = Mock()
    monkeypatch.setattr(asyncio, "create_task", start_pump)
    with pytest.raises(ValueError, match="initial audit failed"):
        asyncio.run(actor._run_pumps())
    start_pump.assert_not_called()
    actor._sync_weights.assert_awaited_once()
