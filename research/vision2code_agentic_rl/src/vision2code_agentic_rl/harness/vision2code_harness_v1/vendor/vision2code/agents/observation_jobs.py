"""Bound image processing without blocking the episode/event/heartbeat loop."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial

_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix='v2c-observation')


async def run_observation(function, *args):
    return await asyncio.get_running_loop().run_in_executor(_POOL, partial(function, *args))
