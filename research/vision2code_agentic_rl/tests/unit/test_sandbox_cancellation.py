# SPDX-License-Identifier: Apache-2.0
"""Repeated cancellation must join sandbox setup/cleanup without losing leases."""

from __future__ import annotations

import asyncio
import threading

import pytest

import vision2code_agentic_rl.harness.vision2code_harness_v1  # noqa: F401
from vision2code.agents import sandbox


async def wait_for(event: threading.Event) -> None:
    async with asyncio.timeout(3):
        while not event.is_set():
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_repeated_cancel_during_setup_still_releases(tmp_path, monkeypatch):
    started = threading.Event()
    finish = threading.Event()
    released = []

    class Lease:
        def release(self):
            released.append(True)

    def prepare(*args):
        started.set()
        assert finish.wait(3)
        return tmp_path, Lease()

    monkeypatch.setattr(sandbox, "prepare", prepare)

    async def run():
        async with sandbox.prepared(tmp_path, {}, {}):
            pytest.fail("cancelled setup entered body")

    task = asyncio.create_task(run())
    await wait_for(started)
    task.cancel()
    await asyncio.sleep(0.02)
    task.cancel()
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert released == [True]


@pytest.mark.asyncio
async def test_cancel_during_cleanup_waits_and_preserves_cancellation(
    tmp_path, monkeypatch
):
    started = threading.Event()
    finish = threading.Event()
    released = []

    class Lease:
        def release(self):
            started.set()
            assert finish.wait(3)
            released.append(True)

    monkeypatch.setattr(sandbox, "prepare", lambda *args: (tmp_path, Lease()))

    async def run():
        async with sandbox.prepared(tmp_path, {}, {}):
            pass

    task = asyncio.create_task(run())
    await wait_for(started)
    task.cancel()
    await asyncio.sleep(0.02)
    task.cancel()
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert released == [True]
