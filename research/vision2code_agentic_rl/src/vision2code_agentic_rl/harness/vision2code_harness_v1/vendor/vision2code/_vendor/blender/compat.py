"""Minimal execution configuration; no training or RL dependencies."""
import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import Field
from vision2code.core.store import atomic, canonical
from vision2code.core.types import Strict


class InfrastructureError(RuntimeError):
    pass


class BlenderConfig(Strict):
    jail: Path
    version: str = "4.5.9"
    build_hash: str = "8bf95cbd38d1"
    workers: int = Field(default=1, ge=1)
    threads: int = Field(default=2, ge=1)
    timeout_seconds: int = 300
    cpu_seconds: int = 240
    memory_mb: int = 8192
    resolution: int = 512
    samples: int = 8
    auxiliary_views: bool = True
    background: Literal['white', 'native'] = 'white'
    max_vertices: int = 600000
    max_objects: int = 2000
    min_faces: int = 1
    source_bytes: int = 1000000
    require_checks: bool = False
    manual: Path | None = None


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def write_json(path, value):
    atomic(Path(path), canonical(value))
