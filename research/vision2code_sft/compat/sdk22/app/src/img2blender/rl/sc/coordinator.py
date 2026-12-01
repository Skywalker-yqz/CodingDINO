"""Gym client for native SC's fixed two-session coordinator.

The request body, original token captures and tool protocol stay unchanged.
Unknown transport termination retains its lease and fails the episode/run.
"""

import asyncio
import os
import time
import uuid
from pathlib import Path

import aiohttp

from img2blender.storage import read_json, write_json


async def rpc(path, payload):
    endpoint = read_json(Path(os.environ["BLENDER_SC_COORDINATOR_FILE"]))["url"]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
        async with session.post(endpoint + path, json=payload) as response:
            response.raise_for_status()
            return await response.json()


class Client:
    def __init__(self, clients, urls, session):
        self.clients = dict(zip(urls, clients, strict=True))
        self.session = session

    async def generate(self, method, body):
        request_id = uuid.uuid4().hex
        submitted = time.monotonic()
        lease = None
        while lease is None or lease["backend"] is None:
            lease = await rpc("/sessions/acquire", dict(session_id=self.session, request_id=request_id))
            if lease["backend"] is None:
                await asyncio.sleep(0.05)
        dispatched = time.monotonic()
        receipt = dict(episode_id=self.session, request_id=request_id, backend=lease["backend"],
                       submitted=submitted, dispatched=dispatched,
                       queue_seconds=dispatched-submitted,
                       dispatch_weight_version=lease["weight_version"], terminal=False)
        path = Path(os.environ["BLENDER_RUN_ROOT"]) / "sc_calls" / self.session / f"{request_id}.json"
        write_json(path, receipt)

        async def complete():
            try:
                result = await getattr(self.clients[lease["backend"]], method)(**body)
                value = result.model_dump() if hasattr(result, "model_dump") else result
                usage = value.get("usage") or {}
                end = await rpc("/sessions/complete", dict(request_id=request_id))
                if end["released"] is not True:
                    raise RuntimeError("Coordinator lost a live request lease")
                receipt.update(terminal=True, finished=time.monotonic(),
                    model_call_seconds=time.monotonic()-dispatched,
                    completion_weight_version=end["weight_version"],
                    version_is_interval=True,  # not a fabricated per-token version
                    input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
                    cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
                return result
            except BaseException as error:
                receipt["error"] = repr(error)
                # Never release an ambiguous request or retry it on another replica.
                raise
            finally:
                write_json(path, receipt)

        task = asyncio.create_task(complete())
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
            raise

    async def create_chat_completion(self, **body):
        return await self.generate("create_chat_completion", body)

    async def create_completion(self, **body):
        return await self.generate("create_completion", body)

    def __getattr__(self, name):
        if name not in ("create_tokenize", "create_detokenize", "list_models"):
            raise AttributeError(name)
        return getattr(next(iter(self.clients.values())), name)


def install(cls):
    def resolve(self, request):
        self._maybe_rebind_endpoint()
        if self.config.endpoint_connection_retries != 0:
            raise RuntimeError("SC routing forbids hidden transport retries")
        episode = request.headers.get("x-blender-episode-id")
        if not episode:
            raise RuntimeError("Missing explicit Blender episode identity")
        return Client(self._clients, list(self.config.base_url), episode)
    cls._resolve_client = resolve
    return cls
