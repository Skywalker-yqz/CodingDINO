"""Authenticated adapter exposing the same episode methods over HTTP."""

import hmac
import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException

from img2blender.config import Config
from img2blender.errors import InfrastructureError, InterruptedAction, ProtocolError


class CreateRequest(Config):
    task_id: str
    request_id: str


class StepRequest(Config):
    request_id: str
    action: dict
    generation: dict


class FinalizeRequest(Config):
    reason: str


def create_app(manager, tasks):
    token = os.environ[manager.config.token_env]
    if len(token) < 16:
        raise ValueError("Service authentication token must be at least 16 characters")
    lookup = {task.id: task for task in tasks}

    async def authorize(authorization: str = Header(default="")):
        if not hmac.compare_digest(authorization, "Bearer " + token):
            raise HTTPException(401, "Invalid environment token")

    @asynccontextmanager
    async def lifespan(app):
        yield
        if hasattr(manager.evaluator, "close"):
            manager.evaluator.close()

    app = FastAPI(dependencies=[Depends(authorize)], lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok", "runtime": manager.identity, "tasks": len(lookup)}

    @app.post("/episodes")
    async def create(body: CreateRequest):
        if body.task_id not in lookup:
            raise HTTPException(404, "Unknown task")
        return await manager.create(lookup[body.task_id], body.request_id)

    @app.get("/episodes/{eid}")
    async def initial(eid: str):
        return manager.initial(eid)

    @app.post("/episodes/{eid}/step")
    async def step(eid: str, body: StepRequest):
        return await manager.step(eid, body.request_id, body.action, body.generation)

    @app.post("/episodes/{eid}/finalize")
    async def finalize(eid: str, body: FinalizeRequest):
        return await manager.finalize(eid, body.reason)

    from fastapi.responses import JSONResponse

    @app.exception_handler(ProtocolError)
    async def protocol_error(request, exc):
        return JSONResponse(status_code=400, content={"error": str(exc), "kind": "protocol"})

    @app.exception_handler(InfrastructureError)
    @app.exception_handler(OSError)
    async def infrastructure_error(request, exc):
        return JSONResponse(
            status_code=409 if isinstance(exc, InterruptedAction) else 503,
            content={"error": str(exc), "kind": "infrastructure"},
        )

    return app
