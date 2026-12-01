# SPDX-License-Identifier: Apache-2.0
import asyncio

import pytest

from nemo_rl.experience.rollout_admission import PendingRollout, RolloutAdmission


def request(benchmark, group, slots):
    return PendingRollout(
        prompt={},
        target_step=None,
        group_id=group,
        benchmark=benchmark,
        required_slots=slots,
        queued_at=0,
    )


@pytest.mark.asyncio
async def test_full_suite_does_not_delay_other_suites_and_fifo_is_preserved():
    gate = RolloutAdmission({"robodojo": 8, "robocasa": 12})
    first, first_lease = await gate.take([request("robodojo", "first", 8)])
    assert first.group_id == "first"
    pending = [
        request("robodojo", "regular", 8),
        request("robodojo", "partially_restored", 1),
        request("robocasa", "available", 8),
    ]
    available, casa_lease = await gate.take(pending)
    assert available.group_id == "available"
    waiter = asyncio.create_task(gate.take(pending))
    await asyncio.sleep(0)
    assert not waiter.done()
    first_lease.close()
    regular, regular_lease = await asyncio.wait_for(waiter, 1)
    assert regular.group_id == "regular"
    regular_lease.close()
    restored, restored_lease = await gate.take(pending)
    assert restored.group_id == "partially_restored"
    restored_lease.close()
    casa_lease.close()
    assert gate.available == gate.capacity


@pytest.mark.asyncio
async def test_sibling_retry_releases_only_newly_sealed_slots():
    gate = RolloutAdmission({"robodojo": 8})
    _, first = await gate.take([request("robodojo", "first", 8)])
    waiter = asyncio.create_task(gate.take([request("robodojo", "restored", 2)]))
    first.seal_sibling(3)
    first.seal_sibling(3)
    await asyncio.sleep(0)
    assert not waiter.done()
    assert gate.available["robodojo"] == 1
    first.seal_sibling(7)
    restored, second = await asyncio.wait_for(waiter, 1)
    assert restored.group_id == "restored"
    assert gate.available["robodojo"] == 0
    first.close()
    first.close()
    assert gate.available["robodojo"] == 6
    second.close()
    assert gate.available == gate.capacity
