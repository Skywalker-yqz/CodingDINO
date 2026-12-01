"""Bounded storage executor, independent of sandbox execution threads.

Await every durable operation before acknowledging it. Cancellation drains a write
already dispatched, so recovery cannot race a late receipt/checkpoint writer.
"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial

_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="v2c-store-io")

async def run_io(function, /, *args, **kwargs):
    future = asyncio.get_running_loop().run_in_executor(_executor, partial(function, *args, **kwargs))
    cancelled = False
    while True:
        try:
            result = await asyncio.shield(future)
            break
        except asyncio.CancelledError:
            cancelled = True
            if future.done():
                # Retrieve write failures; never silently acknowledge a failed receipt.
                result = future.result()
                break
    if cancelled:
        raise asyncio.CancelledError
    return result
