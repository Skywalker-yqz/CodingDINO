# SPDX-License-Identifier: Apache-2.0
"""Select equivalent inference endpoints without using model output quality."""

from dataclasses import dataclass
import math
from typing import Literal, Self

from pydantic import BaseModel, model_validator


class AdaptiveRoutingConfig(BaseModel):
    """Defaults for request routing within one Gym model-server process."""

    # Session mode keeps each trajectory on its hashed engine for prefix reuse.
    # Adaptive mode retains the existing latency and pending-request policy.
    mode: Literal["adaptive", "session", "balanced_session"] = "adaptive"
    # Runtime-injected address of the one shared first-placement coordinator.
    # Generation payloads still go directly to the selected vLLM service.
    coordinator_url: str | None = None
    coordinator_timeout_s: float = 30.0
    coordinator_poll_interval_s: float = 0.25
    ewma_alpha: float = 0.25
    initial_seconds_per_token: float = 0.01
    minimum_observed_tokens: int = 128
    probe_every_requests: int = 64

    @model_validator(mode="after")
    def validate_routing(self) -> Self:
        if not 0 < self.ewma_alpha <= 1:
            raise ValueError("ewma_alpha must be in (0,1]")
        if not (
            math.isfinite(self.coordinator_timeout_s)
            and self.coordinator_timeout_s > 0
            and math.isfinite(self.coordinator_poll_interval_s)
            and self.coordinator_poll_interval_s > 0
            and math.isfinite(self.initial_seconds_per_token)
            and self.initial_seconds_per_token > 0
            and self.minimum_observed_tokens > 0
            and self.probe_every_requests > 0
        ):
            raise ValueError(
                "Routing latency, token floor and probe period must be positive"
            )
        return self


@dataclass
class EndpointLoad:
    """Local outstanding requests and measured transport latency."""

    pending: int
    seconds_per_token: float | None
    last_selected: int


class AdaptiveEndpointRouter:
    """Preserve session affinity or prefer less estimated outstanding work.

    Counts are local to a model-server process, not a cluster-wide queue.
    Completed transport times identify slow endpoints, including thermal
    throttling. The router never reads SVGs, DINO, reward or response content.
    """

    def __init__(self, endpoint_count: int, *, config: AdaptiveRoutingConfig) -> None:
        if endpoint_count < 1:
            raise ValueError("Routing requires at least one inference endpoint")
        self.config = config
        self.endpoints = [EndpointLoad(0, None, 0) for _ in range(endpoint_count)]
        self.requests = 0

    def acquire(self, preferred_index: int) -> int:
        """Reserve an endpoint, preserving the preferred engine in session mode."""
        if not 0 <= preferred_index < len(self.endpoints):
            raise ValueError("Preferred endpoint is outside the configured fleet")
        self.requests += 1

        def cost(index: int) -> tuple[float, int]:
            row = self.endpoints[index]
            latency = (
                row.seconds_per_token
                if row.seconds_per_token is not None
                else self.config.initial_seconds_per_token
            )
            return (
                (row.pending + 1) * latency,
                (index - preferred_index) % len(self.endpoints),
            )

        index = preferred_index
        if self.config.mode == "adaptive":
            index = min(range(len(self.endpoints)), key=cost)
        if (
            self.config.mode == "adaptive"
            and self.requests % self.config.probe_every_requests == 0
        ):
            idle = [
                index for index, row in enumerate(self.endpoints) if row.pending == 0
            ]
            if idle:
                # A cooled endpoint must get a new observation eventually.
                index = min(
                    idle,
                    key=lambda candidate: (
                        self.endpoints[candidate].last_selected,
                        (candidate - preferred_index) % len(self.endpoints),
                    ),
                )
        self.endpoints[index].pending += 1
        self.endpoints[index].last_selected = self.requests
        return index

    def complete(
        self, index: int, *, elapsed_seconds: float, completion_tokens: int
    ) -> None:
        """Release one reservation and learn only from successful token output."""
        row = self.endpoints[index]
        if row.pending < 1:
            raise RuntimeError("Inference reservation was released more than once")
        row.pending -= 1
        if completion_tokens <= 0:
            # Errors, cancellation and empty responses are not fast successes.
            return
        if not math.isfinite(elapsed_seconds) or elapsed_seconds <= 0:
            raise ValueError("Successful inference requires positive finite latency")
        observed = elapsed_seconds / max(
            completion_tokens, self.config.minimum_observed_tokens
        )
        previous = row.seconds_per_token
        row.seconds_per_token = (
            observed
            if previous is None
            else self.config.ewma_alpha * observed
            + (1 - self.config.ewma_alpha) * previous
        )
