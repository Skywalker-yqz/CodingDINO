# SPDX-License-Identifier: Apache-2.0
"""Learner-GPU DINO & Depth service settings and batched image RPC client."""

import base64
import io
import json
import os
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from PIL import Image
from pydantic import BaseModel, Field, model_validator

from vision2code_agentic_rl.rewards.depth import DepthConfig


class DinoServiceConfig(BaseModel, extra="forbid"):
    run_dir: Path
    dino_model: Path = Path("./models/dinov2-large")
    dino_preprocessor: Path
    dino_ranks: tuple[int, ...] = (0, 1)
    depth_ranks: tuple[int, ...] = ()
    dino_memory_bytes: int = Field(default=2 * 1024**3, ge=1024**3, le=4 * 1024**3)
    learner_reserved_bytes: int = Field(default=8 * 1024**3, ge=6 * 1024**3)
    depth: DepthConfig | None = None
    rank_models: dict[int, Path] | None = None
    rpc_batch_size: int = Field(default=32, ge=1, le=128)

    @model_validator(mode="after")
    def validate_rank_models(self) -> "DinoServiceConfig":
        if not self.dino_ranks:
            raise ValueError("At least one DINO scoring rank is required")
        if self.rank_models is not None and set(self.rank_models) != set(
            self.dino_ranks
        ):
            raise ValueError("rank_models must cover exactly the declared dino_ranks")
        if self.depth_ranks and self.depth is None:
            raise ValueError("depth_ranks requires a configured DepthConfig")
        return self

    def model_for_rank(self, rank: int) -> Path:
        if rank not in self.dino_ranks:
            raise ValueError(f"Undeclared DINO scoring rank: {rank}")
        return self.dino_model if self.rank_models is None else self.rank_models[rank]

    @property
    def all_service_ranks(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.dino_ranks) | set(self.depth_ranks)))

    @property
    def endpoint_dir(self) -> Path:
        return self.run_dir / "dino_services"


def encode_image(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class RemoteDinoScorer:
    """Execute DINO and Depth measurements on colocated learner GPU sidecars."""

    def __init__(self, config: DinoServiceConfig):
        self.config = config
        self.lock = threading.Lock()
        self.counter = os.getpid()

    def similarities(self, pairs: list[tuple[Image.Image, Image.Image]]) -> list[float]:
        return self._score_batched(pairs, "dino", self.config.dino_ranks)

    def depth_similarities(
        self, pairs: list[tuple[Image.Image, Image.Image]]
    ) -> list[float]:
        if self.config.depth is None:
            raise ValueError("Depth inference is not configured")
        ranks = self.config.depth_ranks or self.config.dino_ranks
        return self._score_batched(pairs, "depth", ranks)

    def _next_rank(self, ranks: tuple[int, ...]) -> int:
        with self.lock:
            rank = ranks[self.counter % len(ranks)]
            self.counter += 1
        return rank

    def _score_batched(
        self,
        pairs: list[tuple[Image.Image, Image.Image]],
        metric: str,
        ranks: tuple[int, ...],
    ) -> list[float]:
        if not pairs:
            return []
        values: list[float] = []
        chunk_size = self.config.rpc_batch_size
        opener = build_opener(ProxyHandler({}))
        for start in range(0, len(pairs), chunk_size):
            chunk = pairs[start : start + chunk_size]
            rank = self._next_rank(ranks)
            endpoint = json.loads(
                (self.config.endpoint_dir / f"rank_{rank}.json").read_text()
            )
            if len(chunk) > 1:
                batch_req = Request(
                    endpoint["url"] + "/images/score_batch",
                    data=json.dumps(
                        {
                            "pairs": [
                                {
                                    "reference": encode_image(ref),
                                    "generated": encode_image(gen),
                                }
                                for ref, gen in chunk
                            ],
                            "metric": metric,
                        }
                    ).encode(),
                    headers={"Content-Type": "application/json"},
                )
                try:
                    with opener.open(batch_req, timeout=300) as response:
                        values.extend(json.load(response)["scores"])
                    continue
                except HTTPError as err:
                    if err.code != 404:
                        raise
            for reference, generated in chunk:
                single_req = Request(
                    endpoint["url"] + "/images/score",
                    data=json.dumps(
                        {
                            "reference": encode_image(reference),
                            "generated": encode_image(generated),
                            "metric": metric,
                        }
                    ).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with opener.open(single_req, timeout=300) as response:
                    values.append(json.load(response)[metric])
        return values
