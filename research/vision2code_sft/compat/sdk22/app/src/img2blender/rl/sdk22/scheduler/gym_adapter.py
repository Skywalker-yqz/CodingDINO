"""Patch only a private Gym app copy. Protocol and request body are unchanged."""

import asyncio
import hashlib
import json
import os
import time
import uuid
from .affinity import request_hints
from pathlib import Path
import aiohttp


async def rpc(path, payload):
    endpoint = json.loads(Path(os.environ["BLENDER_TURN_ROUTER_FILE"]).read_text())["url"]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
        async with session.post(endpoint + path, json=payload) as response:
            result = await response.json()
            if response.status != 200:
                raise RuntimeError(result)
            return result


class Client:
    def __init__(self, clients, urls, session):
        self.clients, self.urls, self.session = clients, urls, session

    async def generate(self, method, body):
        raw = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode()
        request_id = uuid.uuid4().hex
        # Scheduling tie-break only, never presented as measured prompt tokens.
        prefix_blocks, estimate = request_hints(body)
        submitted = time.monotonic()
        payload = dict(
            request_id=request_id,
            session=self.session,
            input_hash=hashlib.sha256(raw).hexdigest(),
            estimated_tokens=estimate,
            urls=self.urls,
            prefix_blocks=prefix_blocks,
        )
        while True:
            lease = await rpc("/acquire", payload)
            if not lease.get("wait"):
                break
            await asyncio.sleep(0.05)
        dispatched = time.monotonic()

        async def finish_call():
            try:
                result = await getattr(self.clients[lease["replica"]], method)(**body)
            except BaseException as error:
                # No automatic route retry; unknown termination blocks refit.
                await rpc(
                    "/finish", dict(request_id=request_id, terminal=False, detail=repr(error))
                )
                raise
            data = result.model_dump() if hasattr(result, "model_dump") else result
            usage = (data.get("usage") or {}) if isinstance(data, dict) else {}
            cached = (
                usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
            ).get("cached_tokens")
            await rpc(
                "/finish",
                dict(
                    request_id=request_id,
                    terminal=True,
                    detail={
                        "success": True,
                        "queue_seconds": dispatched - submitted,
                        "model_call_seconds": time.monotonic() - dispatched,
                        "input_tokens": usage.get("prompt_tokens", usage.get("input_tokens")),
                        "output_tokens": usage.get("completion_tokens", usage.get("output_tokens")),
                        "cached_tokens": cached,
                    },
                ),
            )
            return result

        task = asyncio.create_task(finish_call())
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            # Keep the lease until the backend returns. Never run a duplicate.
            def consume(done):
                if not done.cancelled():
                    done.exception()

            task.add_done_callback(consume)
            raise

    async def create_chat_completion(self, **body):
        return await self.generate("create_chat_completion", body)

    async def create_completion(self, **body):
        return await self.generate("create_completion", body)

    def __getattr__(self, name):
        # Tokenization and model metadata have no decode/KV ownership.
        if name not in ("create_tokenize", "create_detokenize", "list_models"):
            raise AttributeError("Unqualified client API: " + name)
        return getattr(self.clients[0], name)


def install(cls, session_key):
    def resolve(self, request):
        self._maybe_rebind_endpoint()
        if self.config.endpoint_connection_retries != 0:
            raise RuntimeError("Dynamic route requires transport retries disabled")
        episode_id = request.headers.get("x-blender-episode-id")
        if not episode_id:
            raise RuntimeError("Coordinator requires an explicit episode identity")
        return Client(self._clients, list(self.config.base_url), episode_id)

    cls._resolve_client = resolve
    return cls
