"""Configuration is loaded explicitly at application startup, never on import."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from img2blender.evaluation.geometry_contract import GeometryRewardConfig


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Budget(Config):
    actions: int = Field(default=64, ge=1)
    builds: int = Field(default=6, ge=1)
    queries: int = Field(default=16, ge=0)
    turn_tokens: int = Field(default=32768, ge=1)
    context_tokens: int = Field(default=262144, ge=1)


class WorkflowConfig(Config):
    # Analysis and review are calls of the episode's own model, never an external teacher.
    self_review: bool = False
    preflight_failures: int = Field(default=12, ge=1)
    recover_truncation: bool = False


class BlenderConfig(Config):
    jail: Path
    version: str = "4.5.9"
    build_hash: str = "8bf95cbd38d1"
    workers: int = Field(default=8, ge=1)
    threads: int = Field(default=2, ge=1)
    timeout_seconds: int = Field(default=300, ge=1)
    cpu_seconds: int = Field(default=240, ge=1)
    memory_mb: int = Field(default=8192, ge=512)
    resolution: int = Field(default=640, ge=64)
    samples: int = Field(default=24, ge=1)
    max_vertices: int = Field(default=600000, ge=1)
    max_objects: int = Field(default=500, ge=1)
    min_faces: int = Field(default=8, ge=1)
    source_bytes: int = Field(default=180000, ge=1)
    require_checks: bool = True
    manual: Path | None = None


class ModelConfig(Config):
    endpoint: str
    model: str
    key_env: str = "IMG2BLENDER_API_KEY"
    key_file: Path | None = None
    timeout_seconds: int = Field(default=1800, ge=1)
    retries: int = Field(default=3, ge=1, le=5)
    temperature: float = 0.6
    reasoning_effort: str = "medium"
    max_tokens: int = Field(default=32768, ge=1)
    wire_format: Literal["tools", "json"] = "tools"


class EvaluationConfig(Config):
    mode: Literal["data", "rl", "none"] = "data"
    reward: Literal["dino", "geometry_v1"] = "dino"
    geometry: GeometryRewardConfig | None = None
    reviewer: ModelConfig | None = None
    final_reviewer: ModelConfig | None = None
    dino_model: Path | None = None
    dino_python: Path | None = None


class RunConfig(Config):
    output: Path
    blender: BlenderConfig
    budget: Budget = Field(default_factory=Budget)
    model: ModelConfig | None = None
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    concurrency: int = Field(default=4, ge=1)
    context_policy: Literal["append_only", "compact"] = "append_only"
    prepare_images: bool = True
    workflow: WorkflowConfig = Field(default_factory=WorkflowConfig)
    host: str = "127.0.0.1"
    port: int = Field(default=23110, ge=1024, le=65535)
    token_env: str = "IMG2BLENDER_SERVICE_TOKEN"


def load_config(path: Path) -> RunConfig:
    def read(current, visited):
        current = current.resolve()
        if current in visited:
            raise ValueError("Circular configuration inheritance")
        values = yaml.safe_load(current.read_text())
        parent = values.pop("extends", None)
        if parent is None:
            return values
        base = read(current.parent / parent, visited | {current})

        def merge(target, updates):
            # YAML aliases may share a mapping. Replace only the overridden
            # branch, never mutate a mapping another configuration field uses.
            merged = dict(target)
            for key, value in updates.items():
                if isinstance(value, dict) and isinstance(target.get(key), dict):
                    merged[key] = merge(target[key], value)
                else:
                    merged[key] = value
            return merged

        return merge(base, values)

    config = RunConfig.model_validate(read(path, set()))
    if config.workflow.self_review:
        if config.prepare_images:
            raise ValueError("Self-review workflow prepares references inside the episode")
        if config.evaluation.reviewer or config.evaluation.final_reviewer:
            raise ValueError("Self-review workflow must not call an external reviewer")
    if config.evaluation.mode == "rl":
        if config.context_policy != "append_only" or config.prepare_images:
            raise ValueError("RL requires append-only context and direct reference-image input")
        if config.evaluation.reviewer or config.evaluation.final_reviewer:
            raise ValueError("RL must not call an external visual reviewer")
    if config.evaluation.reward == "geometry_v1":
        if config.evaluation.mode != "rl" or config.evaluation.geometry is None:
            raise ValueError("Geometry reward requires RL mode and private GT")
    return config
