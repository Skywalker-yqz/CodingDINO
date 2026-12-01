from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass
class ModelTurn:
    message: dict
    action: dict
    generation: dict
    raw: dict


class Model(Protocol):
    async def respond(self, messages: list[dict], tools: list[dict], output: Path) -> ModelTurn: ...


class Executor(Protocol):
    async def execute(
        self,
        task: dict,
        source: str,
        output: Path,
        mode: str = "build",
        scene: Path | None = None,
        view: dict | None = None,
    ) -> dict: ...


class Evaluator(Protocol):
    async def assess(self, task, candidate: Path, report: dict) -> dict: ...
    async def terminal(self, task, candidate: Path | None, state: dict) -> dict: ...
