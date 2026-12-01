"""Filter actual GRPO voters, and report all completions without selection bias."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

from nemo_rl.experience.dynamic_sampling import (
    DynamicSamplingBudget,
    StreamingDynamicSampling,
    group_has_no_signal,
)
from nemo_rl.experience.rollout_reassembler import (
    FinalizedGroup,
    FinalizedRollout,
    RolloutReassembler,
)


def group(rewards, *, masked=None, truncated=None):
    return FinalizedGroup(
        meta=None,
        group_min_wv=0,
        group_max_wv=0,
        staging_keys=[],
        total_row_count=len(rewards),
        reward_original=tuple(rewards),
        reward_for_training=tuple(rewards),
        reward_mask_sample=tuple(masked or [False] * len(rewards)),
        reward_truncated=tuple(truncated or [False] * len(rewards)),
    )


@pytest.mark.parametrize(
    "rewards,drop", [([0] * 8, True), ([1] * 8, True), ([0, 1] * 4, False), ([1], True)]
)
def test_binary_groups(rewards, drop):
    assert group_has_no_signal(group(rewards), overlong_filtering=False) is drop


def test_dispatch_budget_caps_attempts_and_reopens_without_losing_inflight():
    async def run():
        budget = DynamicSamplingBudget(min_groups=32, max_attempts=320)
        for _ in range(320):
            budget.dispatch()
        assert budget.at_limit and budget.pending == 320
        waiter = asyncio.create_task(budget.room.wait())
        await asyncio.sleep(0)
        assert not waiter.done()
        with pytest.raises(RuntimeError, match="exceeded its budget"):
            budget.dispatch()
        budget.next_window()
        await asyncio.wait_for(waiter, timeout=1)
        budget.dispatch()
        budget.settle()
        assert budget.attempts == 1 and budget.pending == 320

    asyncio.run(run())


def test_capture_placeholders_and_environment_masks_do_not_vote():
    g = group([0, 1, 1, 1], masked=[True, False, False, False])
    assert group_has_no_signal(g, overlong_filtering=False)
    assert group_has_no_signal(replace(g, loss_multiplier=0), overlong_filtering=False)


def test_overlong_mask_matches_advantage_stage():
    g = group([0, 1, 1, 1], truncated=[True, False, False, False])
    assert group_has_no_signal(g, overlong_filtering=True)
    assert not group_has_no_signal(g, overlong_filtering=False)


def test_float32_training_rewards_decide_equality_not_native_precision():
    g = group([1, 1 + 1e-9])
    g.reward_for_training = (1.0, 1.0)
    assert group_has_no_signal(g, overlong_filtering=False)


@pytest.mark.parametrize(
    "broken",
    [
        lambda g: replace(g, reward_mask_sample=()),
        lambda g: replace(g, loss_multiplier=-1),
        lambda g: replace(g, loss_multiplier=0.25),
        lambda g: replace(g, reward_original=(float("nan"), 1)),
        lambda g: replace(g, reward_for_training=(float("inf"), 1)),
    ],
)
def test_malformed_metadata_fails_loudly(broken):
    with pytest.raises(ValueError):
        group_has_no_signal(broken(group([0, 1])), overlong_filtering=False)


def test_interval_metrics_include_discarded_groups_and_reset():
    sampling = StreamingDynamicSampling(overlong_filtering=False)
    assert sampling.discard(group([0] * 8))
    assert not sampling.discard(group([0, 1] * 4))
    metrics = sampling.drain_metrics()
    assert metrics["dynamic_sampling/unfiltered_reward"] == 0.25
    assert metrics["dynamic_sampling/zero_variance_fraction"] == 0.5
    assert metrics["dynamic_sampling/completed_samples"] == 16
    assert "dynamic_sampling/unfiltered_reward" not in sampling.drain_metrics()


def test_filter_metadata_matches_real_canonical_batch(monkeypatch):

    published = []

    def put_samples(**kwargs):
        published.append(kwargs)

    client = SimpleNamespace(put_samples=put_samples)
    finalizer = RolloutReassembler(
        client,
        partition_id="canonical",
        staging_partition="staging",
        pad_token_id=0,
        max_seq_len=3,
    )
    rows = [
        FinalizedRollout(
            rollout_id="g_g0",
            valid=True,
            rejection_reason=None,
            token_ids=[4, 5, 6],
            token_mask=[0, 1, 1],
            logprobs=[0, -1, -1],
            prompt_len=1,
            reward=1 + 1e-9,
            staging_keys=[],
            min_wv=0,
            max_wv=0,
        ),
        FinalizedRollout(
            rollout_id="g_g1",
            valid=False,
            rejection_reason="missing",
            token_ids=[],
            token_mask=[],
            logprobs=[],
            prompt_len=0,
            reward=0,
            staging_keys=[],
        ),
    ]
    monkeypatch.setattr(
        finalizer,
        "finalize_rollout",
        lambda rid, receipt, *, reward: rows[0 if rid == "g_g0" else 1],
    )
    result = finalizer.finalize_group(
        "g",
        ["g_g0", "g_g1"],
        [None, None],
        [1 + 1e-9, 0],
        mask_sample=[False, False],
        fallback_weight_version=0,
        prompt_idx=0,
    )
    assert result.reward_original == (1 + 1e-9, 0)
    assert result.reward_for_training == (1.0, 0.0)
    assert result.reward_mask_sample == (False, True)
    assert result.reward_truncated == (True, False)
    assert group_has_no_signal(result, overlong_filtering=False)
    assert len(published) == 1
