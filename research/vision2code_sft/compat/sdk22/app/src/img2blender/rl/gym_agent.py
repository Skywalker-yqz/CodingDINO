"""NeMo Gym entry point delegating every model/tool turn to the shared runner."""

import asyncio
import hashlib
import os
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

from fastapi import HTTPException, Request
from nemo_gym.base_resources_server import BaseRunRequest, BaseVerifyResponse
from nemo_gym.base_responses_api_agent import BaseResponsesAPIAgentConfig, SimpleResponsesAPIAgent
from nemo_gym.config_types import ModelServerRef
from nemo_gym.server_utils import get_response_json, raise_for_status

from img2blender.config import load_config
from img2blender.harness.runner import run_episode

from .bridge import NeMoModel, RemoteEnvironment


class BlenderAgentConfig(BaseResponsesAPIAgentConfig):
    model_server: ModelServerRef
    environment_url: str
    environment_config: Path
    max_concurrent_episodes: int = 12
    policy_mode: Literal["synchronous", "single_controller"] = "synchronous"


class BlenderRunRequest(BaseRunRequest):
    task_id: str


class BlenderVerifyResponse(BaseVerifyResponse, extra="allow"):
    pass


class BlenderAgent(SimpleResponsesAPIAgent):
    config: BlenderAgentConfig

    async def responses(self, body):
        raise HTTPException(400, "Use /run with task_id")

    def setup_webserver(self):
        app = super().setup_webserver()
        app.state.admission = asyncio.Semaphore(self.config.max_concurrent_episodes)
        return app

    async def run(self, request: Request, body: BlenderRunRequest) -> BlenderVerifyResponse:
        async with request.app.state.admission:
            config = load_config(self.config.environment_config)
            if config.evaluation.mode != "rl":
                raise ValueError("NeMo requires an RL environment profile")
            env = RemoteEnvironment(
                config, self.config.environment_url, os.environ[config.token_env]
            )
            identity = uuid.uuid4().hex
            cookies = request.cookies

            async def call(payload):
                nonlocal cookies
                response = await self.server_client.post(
                    server_name=self.config.model_server.name,
                    url_path=self.url_path_for_run("/v1/responses", body),
                    json=payload,
                    cookies=cookies,
                    headers={"X-Blender-Episode-Id": identity},
                )
                await raise_for_status(response)
                cookies = response.cookies
                return await get_response_json(response)

            model = NeMoModel(
                call,
                body.responses_create_params.model,
                config.budget,
                body.responses_create_params.model_dump(
                    exclude={"input", "tools"}, exclude_none=True
                ),
                int(hashlib.sha256(identity.encode()).hexdigest()[:8], 16),
                refit_epoch=(Path(os.environ["IMG2BLENDER_REFIT_EPOCH"])
                             if self.config.policy_mode == "synchronous" else None),
            )
            try:
                result = await run_episode(env, model, SimpleNamespace(id=body.task_id), identity)
                payload = body.model_dump(mode="json")
                payload["responses_create_params"]["input"] = model.initial_input
                return BlenderVerifyResponse.model_validate(
                    {
                        **payload,
                        "response": model.response(),
                        "reward": result["state"]["evaluation"]["score"],
                        "episode_id": result["episode_id"],
                        "terminal_response_id": model.response()["id"],
                        "tool_rounds": result["state"]["actions"],
                    }
                )
            finally:
                try:
                    if self.config.policy_mode == "single_controller":
                        from img2blender.rl.sc.coordinator import rpc as sc_rpc
                        await asyncio.shield(sc_rpc("/sessions/release", {"session_id": identity}))
                    elif os.environ.get("BLENDER_TURN_ROUTER_FILE"):
                        from img2blender.rl.sdk22.scheduler.gym_adapter import rpc

                        await asyncio.shield(rpc("/complete_episode", {"session": identity}))
                finally:
                    await env.close()
