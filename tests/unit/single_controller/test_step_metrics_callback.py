# SPDX-License-Identifier: Apache-2.0
"""Exercise reward snapshot callbacks at the real serialized controller boundary."""

import asyncio
from contextlib import nullcontext
from unittest.mock import AsyncMock, Mock
from types import SimpleNamespace

import pytest

from nemo_rl.algorithms.single_controller import SingleControllerActor
from nemo_rl.algorithms.single_controller_utils.config import MasterConfig


@pytest.mark.parametrize(
    "extras", [{}, {"vision2code_rl": {"retain_best_and_latest": False}}]
)
def test_validation_report_with_pydantic_master_config(extras) -> None:
    actor = object.__new__(SingleControllerActor.__ray_metadata__.modified_class)
    actor._master_config = MasterConfig.model_construct(**extras)
    actor._rollout_permitted = asyncio.Event()
    actor._rollout_permitted.set()
    actor._train_steps = 1
    actor._gen, actor._env_handles, actor._logger = object(), {}, Mock()
    actor._step_metrics_callback = None
    actor._step_validation_callback = Mock(return_value={"reward": 0.5})
    asyncio.run(actor._run_step_callbacks({}, is_last_step=True))
    actor._step_validation_callback.assert_called_once()
    assert actor._rollout_permitted.is_set()


def test_reward_snapshot_precedes_validation_with_rollouts_paused() -> None:
    actor = object.__new__(SingleControllerActor.__ray_metadata__.modified_class)
    actor._rollout_permitted = asyncio.Event()
    actor._rollout_permitted.set()
    actor._train_steps = 7
    actor._gen, actor._env_handles, actor._logger = object(), {}, Mock()
    events = []
    metrics = {"reward": 0.75, "loss": -0.01}

    def snapshot(received, step, last):
        assert not actor._rollout_permitted.is_set()
        assert received is metrics and step == 7 and last is False
        events.append("snapshot")

    def validation(*args):
        assert not actor._rollout_permitted.is_set()
        events.append("validation")

    actor._step_metrics_callback = snapshot
    actor._step_validation_callback = validation
    asyncio.run(actor._run_step_callbacks(metrics, is_last_step=False))
    assert events == ["snapshot", "validation"]
    assert actor._rollout_permitted.is_set()


def test_failed_reward_export_resumes_rollouts_and_does_not_run_validation() -> None:
    actor = object.__new__(SingleControllerActor.__ray_metadata__.modified_class)
    actor._rollout_permitted = asyncio.Event()
    actor._rollout_permitted.set()
    actor._train_steps = 1
    actor._step_metrics_callback = Mock(side_effect=RuntimeError("export failed"))
    actor._step_validation_callback = Mock()
    with pytest.raises(RuntimeError, match="export failed"):
        asyncio.run(actor._run_step_callbacks({"reward": 0.8}, is_last_step=False))
    assert actor._rollout_permitted.is_set()
    actor._step_validation_callback.assert_not_called()


def test_pending_validation_uses_restored_version_before_any_new_training():
    actor = object.__new__(SingleControllerActor.__ray_metadata__.modified_class)
    actor._train_steps = actor._trainer_version = 5
    actor._weight_synchronizer = SimpleNamespace(is_stale=True)
    actor._sync_weights = AsyncMock()
    actor._rollout_manager = Mock()
    actor._gen, actor._env_handles, actor._logger = object(), {}, Mock()
    actor._step_validation_callback = Mock(return_value={"step": 5})
    assert asyncio.run(actor.validate_restored_step(5)) == {"step": 5}
    actor._sync_weights.assert_awaited_once()
    actor._rollout_manager.set_weight_version.assert_called_once_with(5)
    actor._step_validation_callback.assert_called_once_with(
        actor._gen, actor._env_handles, actor._logger, 5, False
    )
    assert actor._train_steps == actor._trainer_version == 5


def test_pending_validation_rejects_wrong_optimizer_version():
    actor = object.__new__(SingleControllerActor.__ray_metadata__.modified_class)
    actor._train_steps, actor._trainer_version = 5, 4
    actor._step_validation_callback = Mock()
    with pytest.raises(ValueError, match="exact restored optimizer step"):
        asyncio.run(actor.validate_restored_step(5))
    actor._step_validation_callback.assert_not_called()


@pytest.mark.parametrize("loop_will_exit", [False, True])
def test_checkpoint_callback_receives_updated_policy_even_on_final_step(loop_will_exit):
    actor = object.__new__(SingleControllerActor.__ray_metadata__.modified_class)
    actor._async_cfg = SimpleNamespace(colocated_partial_rollout=True)
    actor._timer = SimpleNamespace(time=lambda _: nullcontext())
    actor._train_steps = 100
    actor._gen = SimpleNamespace(policy_version=99)
    actor._env_handles, actor._logger = {}, Mock()
    actor._rollout_permitted = asyncio.Event()
    actor._step_metrics_callback = None

    async def sync():
        actor._gen.policy_version = 100

    def validation(generation, environments, logger, step, last):
        assert step == generation.policy_version == 100
        assert last is loop_will_exit

    actor._sync_weights = AsyncMock(side_effect=sync)
    actor._step_validation_callback = validation

    async def finish():
        await actor._resume_generation_after_checkpoint(loop_will_exit=loop_will_exit)
        await actor._run_step_callbacks({}, is_last_step=loop_will_exit)

    asyncio.run(finish())
    actor._sync_weights.assert_awaited_once()


def test_final_checkpoint_without_validation_does_not_wake_generation():
    actor = object.__new__(SingleControllerActor.__ray_metadata__.modified_class)
    actor._step_validation_callback = None
    actor._sync_weights = AsyncMock()
    asyncio.run(actor._resume_generation_after_checkpoint(loop_will_exit=True))
    actor._sync_weights.assert_not_awaited()
