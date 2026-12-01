# SPDX-License-Identifier: Apache-2.0
"""Native Gym chat model with optional request routing across equivalent engines."""

from contextvars import ContextVar
import asyncio
import hashlib
from time import monotonic
from uuid import uuid4

from aiohttp import ClientSession, ClientTimeout
from aiohttp.client_exceptions import ClientResponseError

from fastapi import Request
from nemo_gym.base_responses_api_model import Body
from nemo_gym.openai_utils import (
    NeMoGymAsyncOpenAI,
    NeMoGymChatCompletion,
    NeMoGymChatCompletionCreateParamsNonStreaming,
)
from nemo_gym.server_utils import SESSION_ID_KEY
from nemo_gym.token_id_capture.config import token_id_capture_config
from nemo_gym.token_id_capture.sink import NG_CAPTURE_FIELD
from pydantic import BaseModel, Field, PrivateAttr
from fastapi import FastAPI
from responses_api_models.vllm_model.app import VLLMModel, VLLMModelConfig
from vision2code_agentic_rl.inference.routing import (
    AdaptiveEndpointRouter,
    AdaptiveRoutingConfig,
)
from vision2code_agentic_rl.inference.priority import EvaluationPriorityGate


class EvaluationPriorityRequest(BaseModel):
    enabled: bool
    drain_timeout_s: float = Field(default=900, gt=0, le=3600)


class SessionEndRequest(BaseModel):
    session_id: str = Field(min_length=1)


class AdaptiveVLLMModelConfig(VLLMModelConfig):
    """Native model configuration plus transport-only routing settings."""

    adaptive_routing: AdaptiveRoutingConfig = Field(
        default_factory=AdaptiveRoutingConfig
    )


class AdaptiveVLLMModel(VLLMModel):
    """Keep native Gym preprocessing, prefix supply and token capture intact."""

    # Gym loads the component schema from this Pydantic field annotation.
    config: AdaptiveVLLMModelConfig  # pyrefly: ignore [bad-override]
    _router: AdaptiveEndpointRouter = PrivateAttr()
    _selected_endpoint: ContextVar[int | None] = PrivateAttr()
    _priority_gate: EvaluationPriorityGate = PrivateAttr()
    non_generating_model_routes = VLLMModel.non_generating_model_routes | frozenset(
        {
            ("POST", "/svg_evaluation_priority"),
            ("GET", "/svg_inference_metrics"),
            ("POST", "/svg_session_end"),
            ("POST", "/svg_context_length"),
        }
    )

    def _post_init(self) -> None:
        routing = self.config.adaptive_routing
        if routing.mode == "balanced_session" and not routing.coordinator_url:
            raise ValueError("balanced_session requires the shared session coordinator")
        if self.config.endpoint_file or self.config.use_completions_api:
            raise ValueError("Adaptive SVG routing requires fixed chat endpoints")
        global_config = getattr(self.server_client, "global_config_dict", None)
        capture = (
            token_id_capture_config(global_config)
            if global_config is not None
            else None
        )
        ledger_prefixes = (
            capture is not None and capture.token_id_capture.external_staging
        )
        echo_prefixes = (
            self.config.supply_prefix_token_ids
            and self.config.request_prompt_and_generation_token_ids
        )
        if not (ledger_prefixes or echo_prefixes):
            raise ValueError("Adaptive SVG routing requires explicit native prefixes")
        super()._post_init()
        self._router = AdaptiveEndpointRouter(
            len(self._clients), config=self.config.adaptive_routing
        )
        self._selected_endpoint = ContextVar("svg_endpoint", default=None)
        self._priority_gate = EvaluationPriorityGate()

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()

        @app.post("/svg_evaluation_priority")
        async def evaluation_priority(body: EvaluationPriorityRequest) -> dict:
            return await self._priority_gate.set_priority(
                body.enabled, drain_timeout_s=body.drain_timeout_s
            )

        @app.get("/svg_inference_metrics")
        async def inference_metrics() -> dict:
            return self._priority_gate.snapshot()

        app.add_api_route("/svg_context_length", self.context_length, methods=["POST"])

        @app.post("/svg_session_end")
        async def session_end(body: SessionEndRequest) -> dict:
            routing = self.config.adaptive_routing
            if routing.mode != "balanced_session":
                return {"released": False}
            async with ClientSession(
                timeout=ClientTimeout(total=routing.coordinator_timeout_s),
                trust_env=False,
            ) as client:
                async with client.post(
                    f"{routing.coordinator_url}/sessions/end",
                    json={"session_id": body.session_id},
                ) as response:
                    response.raise_for_status()
                    return await response.json()

        return app

    async def context_length(
        self,
        request: Request,
        body: NeMoGymChatCompletionCreateParamsNonStreaming = Body(),
    ) -> dict:
        """Count the engine's expanded multimodal prompt without GPU generation."""
        metadata = body.metadata or {}
        if metadata.get("svg_context_probe") != "true":
            raise ValueError("Context counting requires an explicit probe request")
        async with self._priority_gate.admit(
            validation=metadata.get("svg_rollout_split") == "validation"
        ):
            outbound = self._preprocess_chat_completion_create_params(
                request, body.model_dump(exclude_unset=True)
            )
            client = self._resolve_client(request)
            try:
                result = await client.create_tokenize(
                    **self._get_tokenize_chat_body(outbound)
                )
            except ClientResponseError as error:
                if error.status != 400 or "context length" not in (
                    error.response_content.decode()
                ):
                    raise
                response = self._create_empty_chat_completion()
                response.choices[0].finish_reason = "length"
                return response.model_dump()
            tokens, count = result["tokens"], result["count"]
            if not isinstance(tokens, list) or count != len(tokens) or count <= 0:
                raise ValueError("Tokenizer returned an invalid context length")
            prefix = outbound.get("required_prefix_token_ids") or []
            if tokens[: len(prefix)] != prefix:
                raise ValueError("Tokenizer changed the sampled token prefix")
            # The previous one-token measurement rejected a completely full
            # context. Preserve that boundary, including after compaction.
            if count >= result["max_model_len"]:
                response = self._create_empty_chat_completion()
                response.choices[0].finish_reason = "length"
                return response.model_dump()
            return {"usage": {"prompt_tokens": count}, "context_probe": "tokenize"}

    def _resolve_client(self, request: Request) -> NeMoGymAsyncOpenAI:
        selected = self._selected_endpoint.get()
        if selected is None:
            return super()._resolve_client(request)
        return self._clients[selected]

    def _preprocess_chat_completion_create_params(
        self, request: Request, body_dict: dict
    ) -> dict:
        outbound = super()._preprocess_chat_completion_create_params(request, body_dict)
        top_logprobs = (self.config.sampling_overrides or {}).get("top_logprobs")
        if NG_CAPTURE_FIELD in outbound and top_logprobs is not None:
            # Gym's external staging defaults to chosen-token logprobs. Apply
            # the configured candidate count after the capture handler runs.
            outbound["top_logprobs"] = top_logprobs
        return outbound

    async def chat_completions(
        self,
        request: Request,
        body: NeMoGymChatCompletionCreateParamsNonStreaming = Body(),
    ) -> NeMoGymChatCompletion:
        validation = (body.metadata or {}).get("svg_rollout_split") == "validation"
        if self.config.adaptive_routing.mode == "balanced_session":
            return await self._balanced_session_chat(
                request,
                body,
                (body.metadata or {}).get(
                    "svg_routing_session", request.session[SESSION_ID_KEY]
                ),
                validation=validation,
            )
        async with self._priority_gate.admit(validation=validation):
            return await self._affine_chat_completions(request, body)

    async def _affine_chat_completions(
        self,
        request: Request,
        body: NeMoGymChatCompletionCreateParamsNonStreaming,
    ) -> NeMoGymChatCompletion:
        session_id = request.session[SESSION_ID_KEY]
        digest = hashlib.sha256(session_id.encode("utf-8")).digest()
        preferred = int.from_bytes(digest[:8], byteorder="big") % len(self._clients)
        return await self._chat_on_endpoint(request, body, preferred)

    async def _balanced_session_chat(
        self,
        request: Request,
        body: NeMoGymChatCompletionCreateParamsNonStreaming,
        session_id: str,
        *,
        validation: bool,
    ) -> NeMoGymChatCompletion:
        routing = self.config.adaptive_routing
        request_id = str(uuid4())
        async with ClientSession(
            timeout=ClientTimeout(total=routing.coordinator_timeout_s),
            trust_env=False,
        ) as client:

            async def call(action: str) -> dict:
                async with client.post(
                    f"{routing.coordinator_url}/sessions/{action}",
                    json={"session_id": session_id, "request_id": request_id},
                ) as response:
                    response.raise_for_status()
                    return await response.json()

            async def finish_control_call(action: str) -> dict:
                # Finish a small control transaction even if its caller is
                # cancelled, so release cannot overtake a pending reservation.
                task = asyncio.create_task(call(action))
                try:
                    return await asyncio.shield(task)
                except asyncio.CancelledError:
                    await task
                    raise

            try:
                while True:
                    # Queued sessions do not hold the evaluation drain open.
                    async with self._priority_gate.admit(validation=validation):
                        reservation = await finish_control_call("acquire")
                        if reservation["backend"] is not None:
                            endpoints = self.config.base_url
                            if isinstance(endpoints, str):
                                endpoints = [endpoints]
                            selected = endpoints.index(reservation["backend"])
                            return await self._chat_on_endpoint(request, body, selected)
                    await asyncio.sleep(routing.coordinator_poll_interval_s)
            finally:
                # Also removes waiting requests on cancellation. Keeping the wait
                # registered between polls makes fleet queue metrics meaningful.
                await finish_control_call("complete")

    async def _chat_on_endpoint(
        self,
        request: Request,
        body: NeMoGymChatCompletionCreateParamsNonStreaming,
        preferred: int,
    ) -> NeMoGymChatCompletion:
        selected = self._router.acquire(preferred)
        context_token = self._selected_endpoint.set(selected)
        started = monotonic()
        completion_tokens = 0
        try:
            response = await super().chat_completions(request, body)
            if response.usage is not None:
                completion_tokens = response.usage.completion_tokens
        finally:
            self._selected_endpoint.reset(context_token)
            self._router.complete(
                selected,
                elapsed_seconds=monotonic() - started,
                completion_tokens=completion_tokens,
            )
        return response
