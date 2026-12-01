# SPDX-License-Identifier: Apache-2.0
"""Colocated GPU DINOv2 / DINOv3 / Depth-Anything reward HTTP sidecar."""

import argparse
import asyncio
import base64
import io
import json
import os
import socket
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, Field

from vision2code_agentic_rl.harness.common.workspace import atomic_write
from vision2code_agentic_rl.rewards.depth import DepthScorer
from vision2code_agentic_rl.rewards.dino import DinoServiceConfig
from vision2code_agentic_rl.rewards.encoders import DinoScorer


class EncodedPair(BaseModel, extra="forbid"):
    reference: str = Field(max_length=32 * 1024**2)
    generated: str = Field(max_length=32 * 1024**2)


class ImagePairRequest(EncodedPair):
    metric: Literal["dino", "depth"] = "dino"


class ImageBatchRequest(BaseModel, extra="forbid"):
    pairs: list[EncodedPair] = Field(min_length=1, max_length=128)
    metric: Literal["dino", "depth"] = "dino"


def create_reward_app(
    config: DinoServiceConfig, device: str, rank: int
) -> FastAPI:
    import torch

    host_dino = rank in config.dino_ranks
    host_depth = config.depth is not None and (
        rank in config.depth_ranks
        or (not config.depth_ranks and rank in config.dino_ranks)
    )
    encoder_path = config.model_for_rank(rank) if host_dino else None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        preprocessing = json.loads(config.dino_preprocessor.read_text())
        if (
            preprocessing["size"] != {"height": 448, "width": 448}
            or preprocessing["do_center_crop"]
        ):
            raise ValueError("Learner DINO requires full-image resize to 448x448")
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(
            config.dino_memory_bytes / total, device
        )
        white = Image.new("RGB", (448, 448), "white")
        red = Image.new("RGB", (448, 448), "red")
        app.state.scorer = (
            DinoScorer(encoder_path, device, config.dino_preprocessor)
            if encoder_path is not None
            else None
        )
        if app.state.scorer is not None:
            app.state.scorer.similarities([(white, red)])
        app.state.depth = (
            DepthScorer(config.depth, device) if host_depth and config.depth else None
        )
        if app.state.depth is not None:
            app.state.depth.similarities([(white, white)])
        app.state.lock = asyncio.Semaphore(1)
        app.state.completed = 0
        yield

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {
            "role": "gpu_dino",
            "rank": rank,
            "resolution": 448,
            "dino_enabled": app.state.scorer is not None,
            "depth_enabled": app.state.depth is not None,
            "encoder_model_path": str(encoder_path) if encoder_path else None,
            "completed": app.state.completed,
        }

    def _decode_pairs(items: list[EncodedPair]) -> list[tuple[Image.Image, Image.Image]]:
        decoded: list[tuple[Image.Image, Image.Image]] = []
        for item in items:
            with (
                Image.open(
                    io.BytesIO(base64.b64decode(item.reference, validate=True))
                ) as a,
                Image.open(
                    io.BytesIO(base64.b64decode(item.generated, validate=True))
                ) as b,
            ):
                decoded.append((a.convert("RGB"), b.convert("RGB")))
        return decoded

    @app.post("/images/score")
    async def score_image(body: ImagePairRequest):
        scorer = app.state.scorer if body.metric == "dino" else app.state.depth
        if scorer is None:
            raise HTTPException(400, f"{body.metric} inference is disabled on rank {rank}")

        def compute() -> float:
            pairs = _decode_pairs([body])
            return scorer.similarities(pairs)[0]

        async with app.state.lock:
            value = await asyncio.to_thread(compute)
            app.state.completed += 1
        return {body.metric: value}

    @app.post("/images/score_batch")
    async def score_batch(body: ImageBatchRequest):
        scorer = app.state.scorer if body.metric == "dino" else app.state.depth
        if scorer is None:
            raise HTTPException(400, f"{body.metric} inference is disabled on rank {rank}")

        def compute() -> list[float]:
            pairs = _decode_pairs(body.pairs)
            return scorer.similarities(pairs)

        async with app.state.lock:
            scores = await asyncio.to_thread(compute)
            app.state.completed += len(scores)
        return {"metric": body.metric, "scores": scores}

    return app


def _watch_parent(parent_pid: int) -> None:
    import threading

    def loop() -> None:
        while True:
            if os.getppid() != parent_pid:
                try:
                    os.kill(parent_pid, 0)
                except OSError:
                    os._exit(0)
            time.sleep(2.0)

    threading.Thread(target=loop, daemon=True).start()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", type=str, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--parent-pid", type=int)
    args = parser.parse_args()

    if args.parent_pid is not None:
        _watch_parent(args.parent_pid)

    config = DinoServiceConfig.model_validate_json(args.config.read_text())
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", 0))
    port = sock.getsockname()[1]
    host = socket.gethostbyname(socket.gethostname())
    config.endpoint_dir.mkdir(parents=True, exist_ok=True)
    atomic_write(
        config.endpoint_dir / f"rank_{args.rank}.json",
        json.dumps(
            {
                "rank": args.rank,
                "host": host,
                "port": port,
                "url": f"http://{host}:{port}",
                "pid": os.getpid(),
            },
            indent=2,
        ).encode(),
    )
    app = create_reward_app(config, args.device, args.rank)
    config_uvicorn = uvicorn.Config(app, host="0.0.0.0", port=port, access_log=False)
    server = uvicorn.Server(config_uvicorn)
    server.run(sockets=[sock])


if __name__ == "__main__":
    main()
